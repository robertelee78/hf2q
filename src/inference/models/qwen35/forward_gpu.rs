//! End-to-end GPU forward pass for `Qwen35Model` (ADR-013 P11).
//!
//! Wires together every GPU component delivered by P7b–P9b into a single
//! `Qwen35Model::forward_gpu` callable from the `hf2q generate` entrypoint.
//!
//! # Flow
//!
//! ```text
//! tokens → embed_tokens_gpu    → hidden[seq, H]
//!   for each layer i:
//!     attn_out = {DeltaNet GPU | FullAttn GPU}(hidden, positions, cache[i])
//!     hidden   = hidden + attn_out
//!     ffn_out  = {DenseSwiGLU GPU | MoE GPU}(hidden, layer_weights)
//!     hidden   = hidden + ffn_out
//!   final_norm + lm_head GPU   → logits[seq, vocab]
//! return logits
//! ```
//!
//! # Embedding and output head
//!
//! Production GGUF models gather selected rows directly from the artifact's
//! native embedding blocks; synthetic fixtures retain the CPU F32 path. The
//! final output head applies RMSNorm and a projection against the exact native
//! GGUF tensor (or the explicit F32 synthetic/replacement representation).
//!
//! # KV-cache slot indexing
//!
//! [`super::kv_cache::HybridKvCache::slot_index_for_layer`] translates a
//! model layer index to the per-type cache rank.  For P11 prefill semantics
//! we pass zeroed CPU state into the delta-net kernel and ignore the returned
//! new state (stateless prefill — decode KV integration is P13+).
//!
//! # Parity contract
//!
//! `|logits_gpu[i] − logits_cpu[i]|_∞ < 1e-2` against `forward_cpu` on the
//! same synthetic model (4 layers, 3 DeltaNet + 1 FullAttn, small dims).
//! This stacks the per-phase BF16-cast tolerances (≤1e-3 per projection over
//! ≈8 projections across the 4-layer stack).

use anyhow::{anyhow, ensure, Context, Result};
use mlx_native::ops::copy::dispatch_copy_f32;
use mlx_native::ops::elementwise::elementwise_add;
use mlx_native::{DType, GgmlType, KernelRegistry, MlxBuffer, MlxDevice};
use std::sync::OnceLock;

use super::delta_net::DeltaNetLayerShape;
use super::encoder_stage::LayerEncoder;
use super::ffn::{DenseFfnShape, MoeFfnShape};
use super::full_attn::FullAttnShape;
use super::gpu_delta_net::{
    build_delta_net_layer, build_delta_net_layer_decode_into, build_delta_net_layer_with_arena,
    DeltaNetWeightsGpu,
};
use super::gpu_ffn::{
    build_dense_ffn_layer_gpu, build_dense_ffn_layer_gpu_q_into,
    build_dense_ffn_layer_gpu_q_into_with_arena, build_dense_ffn_layer_gpu_q_split_profile,
    build_moe_ffn_layer_gpu, build_moe_ffn_layer_gpu_q_into,
    build_moe_ffn_layer_gpu_q_into_with_arena, DenseFfnWeightsGpu, DenseFfnWeightsGpuQ,
    MoeFfnWeightsGpu, MoeFfnWeightsGpuQ,
};
use super::gpu_full_attn::{
    apply_gated_attn_layer_decode_into, apply_linear_projection_f32_into_with_ggml_type,
    apply_linear_projection_f32_with_ggml_type, build_gated_attn_layer, download_f32, upload_f32,
    upload_f32_into, upload_f32_weight, FullAttnWeightsGpu,
};
use super::io_heads::embed_tokens;
use super::kv_cache::HybridKvCache;
use super::model::{Qwen35FfnWeights, Qwen35LayerWeights, Qwen35Model};
use super::Qwen35Config;
use crate::core::traits::activation_capture::LayerActivations;
use crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession;
// ADR-040 Phase B4a (2026-05-23) — multi-seq slot identity threaded
// through the public prefill surface. `SlotId(0)` preserves byte-
// equivalence with the pre-ADR-040 single-seq path; `SlotId(N>0)`
// rebases CPU cursor reads/writes to `current_len[N]` and is
// bounds-checked against `kv_cache.n_seqs` at the public entry.
use crate::serve::forward_mlx_shared::MlxQWeight;
use crate::serve::multi_seq_kv::SlotId;
use mlx_native::ops::argmax::dispatch_argmax_f32;
use mlx_native::ops::fused_norm_add::dispatch_fused_residual_norm_f32;
use mlx_native::ops::rms_norm;

/// Joint B-row decode shares this module's thread-local weight cache.
#[path = "joint_decode.rs"]
mod joint_decode;
pub(crate) use joint_decode::{Qwen35JointOutput, Qwen35JointRow, Qwen35JointRowOutput};

/// Joint MTP verify windows and their replay commit run the joint graph.
#[path = "joint_verify.rs"]
mod joint_verify;
pub(crate) use joint_verify::{Qwen35JointVerify, Qwen35JointVerifyLane, Qwen35JointVerifyPending};

/// Segment views own the shared attention roots until the outer checked drain,
/// including when the layer loop returns an error before its terminal wait.
struct JointSegmentScratch {
    fa: Option<(super::FaPrefillArena, super::FaProjectionsArena, MlxBuffer)>,
    /// MoE FFN scratch of a segment the layer is built for on its
    /// own (`None` for a segment served by the forward-wide call).
    moe: Option<super::MoeFfnArena>,
    /// Gathered full-attention input rows of a segment whose rows
    /// are not contiguous in the forward.
    gather: Vec<MlxBuffer>,
}

/// Large Qwen prefills are intentionally drained at every layer boundary.
/// K>1 is a decode/short-row throughput optimization; on a substantial
/// prompt it widens the asynchronous error-observation window after a Metal
/// watchdog fault. The outer serving scheduler separately caps prompt rows,
/// while this graph-level guard protects every direct forward entry point.
fn effective_ffn_terminal_k_batch(seq_len: u32, configured: usize) -> usize {
    if seq_len > 32 {
        1
    } else {
        configured.max(1)
    }
}

/// Block until every command buffer already committed on the device queue
/// has run. The layer loop calls this before a host copy of the residual
/// stream whose producer was committed without a wait.
fn wait_for_committed_gpu_work(device: &MlxDevice) -> Result<()> {
    // A pipelined forward first waits for, and reads the status of, every
    // command buffer it committed without a wait.
    let settled = super::encoder_stage::settle_submitted();
    let drained = device
        .command_encoder()
        .map(crate::inference::native_observation::encoder)
        .context("host-read drain encoder")
        .and_then(|mut encoder| {
            encoder
                .commit_and_wait_labeled("qwen35.forward.host_read_drain")
                .context("host-read drain")
        });
    settled.and(drained)
}

/// Whether every layer of the model runs its prompt-prefill products on the
/// prepared kernel in the open prefill scope: the condition under which a
/// folded or joint forward is exact, and the route the per-layer scratch
/// bound is derived for.
fn prefill_layers_prepared(
    layers: &[LayerWeightsGpu],
    cfg: &Qwen35Config,
    routes: super::prefill_fold::UnfoldedRoutes,
) -> bool {
    let shape = DeltaNetLayerShape::from_config(cfg);
    layers.iter().all(|layer| {
        let (ffn, linear) = match layer {
            LayerWeightsGpu::FullAttn { ffn, .. } => (ffn, None),
            LayerWeightsGpu::LinearAttn { attn, ffn } => (ffn, Some(attn)),
        };
        let ffn_exact = match ffn {
            FfnWeightsGpu::DenseQ(weights) => {
                super::gpu_ffn::dense_prefill_products_prepared(weights, 2)
            }
            FfnWeightsGpu::MoeQ(_) => !routes.moe_route_override,
            FfnWeightsGpu::Dense(_) | FfnWeightsGpu::Moe(_) => false,
        };
        ffn_exact
            && linear.is_none_or(|weights| {
                shape.d_k % 32 == 0
                    && shape.d_k <= 128
                    && super::gpu_delta_net::prefill_products_prepared(
                        weights,
                        shape.hidden_size,
                        shape.n_k_heads,
                        shape.n_v_heads,
                        shape.d_k,
                        shape.d_v,
                    )
            })
    })
}

/// Whether no layer of a prompt prefill asks for more scratch than the bound
/// derived for the prepared route. A product on the stock kernel writes into
/// the forward's arenas and asks for less; only an F32 weight, which is cast
/// into scratch of its own, and the F32 FFNs are outside the bound.
fn prefill_scratch_bounded(layers: &[LayerWeightsGpu], cfg: &Qwen35Config) -> bool {
    let native = |weight: &MlxBuffer| weight.dtype() != DType::F32;
    cfg.head_dim == 256
        && layers.iter().all(|layer| {
            let (ffn, projections) = match layer {
                LayerWeightsGpu::FullAttn { attn, ffn } => (
                    ffn,
                    native(&attn.wk) && native(&attn.wv) && native(&attn.wo)
                        && match &attn.q_gate {
                            super::gpu_full_attn::FullAttnQGateWeightsGpu::Fused { weight, .. } => native(weight),
                            super::gpu_full_attn::FullAttnQGateWeightsGpu::Split { wq, w_gate, .. } => {
                                native(wq) && native(w_gate)
                            }
                        },
                ),
                LayerWeightsGpu::LinearAttn { attn, ffn } => (
                    ffn,
                    [&attn.attn_qkv, &attn.attn_gate, &attn.ssm_alpha, &attn.ssm_beta, &attn.ssm_out]
                        .into_iter()
                        .all(native),
                ),
            };
            projections
                && match ffn {
                    FfnWeightsGpu::DenseQ(weights) => {
                        native(&weights.gate_q) && native(&weights.up_q) && native(&weights.down_q)
                    }
                    FfnWeightsGpu::MoeQ(_) => true,
                    FfnWeightsGpu::Dense(_) | FfnWeightsGpu::Moe(_) => false,
                }
        })
}

/// Whether a multi-row forward takes its pooled scratch back at a layer's
/// host wait. `HF2Q_DENSE_Q_ARENA_RESET=0` (a diagnostic) turns that off:
/// scratch then stays out for the whole forward, so nothing that relies on
/// the recycling may run: no fold, no joint forward, no skipped host wait,
/// and with them no pool caps.
pub(crate) fn layer_scratch_resets() -> bool {
    super::execution_dispatch::dense_q_arena_reset_enabled()
}

/// Whether a forward that skips host waits has so much scratch out that the
/// layer now ending must wait
/// ([`super::prefill_prepared::WAIT_LAYERS_WINDOW_SCRATCH_BYTES`]): the pool
/// takes its buffers back only at a host wait. Evaluated when the layer has
/// allocated, so what is out exceeds the threshold by at most this layer's
/// scratch.
fn window_scratch_full(pipelined_layers: bool) -> bool {
    pipelined_layers
        && super::decode_pool::issued_bytes() > super::prefill_prepared::window_scratch_threshold()
}

/// Block until every command buffer a failed forward committed has run.
/// The forward's kept command buffers were waited for one by one when its
/// scope ended ([`super::encoder_stage::SubmittedCommands`]); this covers
/// the stage command buffers it released at commit. A drain that fails is
/// logged: the forward's own error is the one the caller gets.
fn drain_after_failed_forward() {
    let device = GPU_CACHE.with(|cell| {
        cell.try_borrow()
            .ok()
            .and_then(|guard| guard.as_ref().map(|cache| cache.device.clone()))
    });
    let Some(device) = device else {
        return;
    };
    let drained = device
        .command_encoder()
        .map(crate::inference::native_observation::encoder)
        .context("failed-forward drain encoder")
        .and_then(|mut encoder| {
            encoder
                .commit_and_wait_labeled("qwen35.forward.failed_drain")
                .context("failed-forward drain")
        });
    if let Err(error) = drained {
        tracing::warn!(error = %format!("{error:#}"), "Qwen forward: drain after a failed forward failed");
    }
}

// ================================================================
// Debug dump helpers (HF2Q_DUMP_LAYER_N / HF2Q_DUMP_LAYER_ACTIVATIONS env gates)
// ================================================================

/// Returns Some(n) if HF2Q_DUMP_LAYER_N=n env var is set, else None.
fn dump_layer_n() -> Option<usize> {
    static CACHE: OnceLock<Option<usize>> = OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("HF2Q_DUMP_LAYER_N")
            .ok()
            .and_then(|s| s.parse().ok())
    })
}

/// Returns the path prefix for HF2Q_DUMP_LAYER_ACTIVATIONS, or None.
/// When set, write per-layer last-token hidden state as f32 binary to
/// `<prefix>NN.bin` after each layer's residual add.
fn dump_layer_activations_prefix() -> Option<String> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE
        .get_or_init(|| std::env::var("HF2Q_DUMP_LAYER_ACTIVATIONS").ok())
        .clone()
}

fn print_and_reset_cb_profile(label: &str) {
    if std::env::var("MLX_PROFILE_CB").is_err()
        || crate::inference::stage_profile::owns_native_profile_tables()
    {
        return;
    }

    let table = mlx_native::kernel_profile::dump();
    if table.is_empty() {
        return;
    }

    let total_ns: u64 = table.iter().map(|(_, e)| e.total_ns).sum();
    eprintln!(
        "[CB_PROFILE:{label}] total={:.2}ms across {} labels:",
        total_ns as f64 / 1e6,
        table.len()
    );
    for (entry_label, e) in table.iter().take(20) {
        let avg_us = if e.count > 0 {
            e.total_ns as f64 / e.count as f64 / 1000.0
        } else {
            0.0
        };
        let pct = if total_ns > 0 {
            100.0 * e.total_ns as f64 / total_ns as f64
        } else {
            0.0
        };
        eprintln!(
            "  {:>5.1}%  {:>8.2}ms  count={:<4}  avg={:>6.1}µs  min={:>5.1}µs  max={:>5.1}µs  {}",
            pct,
            e.total_ns as f64 / 1e6,
            e.count,
            avg_us,
            e.min_ns as f64 / 1000.0,
            e.max_ns as f64 / 1000.0,
            entry_label,
        );
    }
    mlx_native::kernel_profile::reset();
}

/// Write `hidden` [seq, H] as f32 bytes to `path`.
///
/// By default writes only the last-token row (matches pre-iter-279
/// behavior — the embed-decode use case).
///
/// **ADR-028 iter-279**: when `HF2Q_DUMP_LAYER_ALL=1` AND seq_len > 1,
/// writes ALL `seq_len` rows.  Used by the K1 spec-decode trajectory
/// divergence bisect: compare K1's hidden[layer L][position 0] to
/// MTP-off's hidden[layer L][token 0] — they should be IDENTICAL if
/// the qwen35 forward correctly handles batched-vs-sequential.  See
/// `delta_net_layer_seq1_plus_seq1_eq_seq2_at_same_initial_state`
/// (iter-276) — proven at the LAYER level; this dump tests the FULL
/// forward chain across all 64 layers.
fn dump_layer_bin(path: &str, buf: &MlxBuffer, seq_len: u32, hidden_size: u32) {
    let dump_all = std::env::var("HF2Q_DUMP_LAYER_ALL").as_deref() == Ok("1");
    match download_f32(buf) {
        Ok(data) => {
            let h = hidden_size as usize;
            let row = if dump_all && seq_len > 1 {
                // Write all seq_len rows for K1 trajectory bisect.
                let total = (seq_len as usize) * h;
                &data[..total.min(data.len())]
            } else {
                let last_start = ((seq_len as usize).saturating_sub(1)) * h;
                &data[last_start..last_start + h.min(data.len().saturating_sub(last_start))]
            };
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4) };
            if let Err(e) = std::fs::write(path, bytes) {
                eprintln!("[DUMP_LAYER] write {path} failed: {e}");
            } else {
                let rows_written = if dump_all && seq_len > 1 {
                    seq_len as usize
                } else {
                    1
                };
                eprintln!(
                    "[DUMP_LAYER] wrote {} f32 ({} row{}) → {path}",
                    row.len(),
                    rows_written,
                    if rows_written == 1 { "" } else { "s" }
                );
            }
        }
        Err(e) => eprintln!("[DUMP_LAYER] download failed for {path}: {e}"),
    }
}

/// Write the embedding (token 0 row, since seq=1 during decode) as f32 bytes.
fn dump_embed_bin(prefix: &str, buf: &MlxBuffer, seq_len: u32, hidden_size: u32) {
    let path = format!("{prefix}embed.bin");
    dump_layer_bin(&path, buf, seq_len, hidden_size);
}

/// Print stats of the last-token row of a hidden buffer to stderr.
fn dump_hidden_stats(label: &str, buf: &MlxBuffer, seq_len: u32, hidden_size: u32) {
    match download_f32(buf) {
        Ok(data) => {
            let seq = seq_len as usize;
            let h = hidden_size as usize;
            let last_start = (seq - 1) * h;
            let row = &data[last_start..last_start + h.min(data.len() - last_start)];
            let sum_sq: f32 = row.iter().map(|x| x * x).sum();
            let rms = (sum_sq / h as f32).sqrt();
            let max_abs = row.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let max_tok: f32 = if seq > 0 {
                let tok0 = &data[0..h];
                tok0.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
            } else {
                0.0
            };
            eprintln!(
                "[DUMP] {} last-tok: rms={:.4} max_abs={:.4} tok0_max_abs={:.4} seq={} h={}",
                label, rms, max_abs, max_tok, seq, h
            );
            // Also print first 8 values of last token
            let preview: Vec<String> = row[..8.min(row.len())]
                .iter()
                .map(|x| format!("{:.4}", x))
                .collect();
            eprintln!("[DUMP]   first8={}", preview.join(", "));
        }
        Err(e) => eprintln!("[DUMP] {} download failed: {e}", label),
    }
}

// ================================================================
// Per-session GPU state cache
// ================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputHeadMode {
    All,
    Last,
    /// Embeddings-as-chat-model path (Wedge-3 / iter-216 Phase A).
    /// Apply only the final RMSNorm to the last token's hidden state and
    /// return the F32 vector of length `hidden_size`.  Skips the
    /// `lm_head` matmul because no logits are needed; the L2-norm step
    /// is owned by the caller (`forward_embed_last`).
    EmbedLast,
    /// Top-K logits over the last prefill row only (ADR-005 iter-25).
    ///
    /// Same upstream pipeline as [`OutputHeadMode::Last`] but the
    /// output-head step replaces the `download_f32` of the full vocab
    /// with a GPU `top_k_f32` dispatch, returning only the top-K
    /// (index, value) pairs (~K*8 bytes vs ~600 KB for the full vocab
    /// on Qwen3.6's 248K-entry vocab).  Skips the dominant CPU partial
    /// sort (`select_nth_unstable_by`) in `sampler_pure::sample_token`,
    /// the bottleneck behind sampling decode 117 t/s vs greedy 130 t/s.
    ///
    /// `k` must be in `[1, 128]` (kernel `MAX_K`).  The host-side
    /// `Vec<f32>` returned by `forward_gpu_impl` is empty for this mode;
    /// the actual (indices, values) pair is stashed via the
    /// `topk_out: Option<&mut Option<(Vec<u32>, Vec<f32>)>>` out
    /// parameter that the caller threads in.
    TopK {
        k: u32,
    },
}

/// What [`Qwen35Model::forward_gpu_last_logits_folded`] returns: the logits
/// of the chunk's last row, the logits of the last content row, and the
/// stable-boundary checkpoint taken inside the forward. The checkpoint is a
/// result of its own: the forward has run and the slot holds both segments
/// whether or not the checkpoint could be assembled, and the caller treats
/// a failed one as it treats a failed snapshot between two forwards.
pub(crate) struct FoldedPrefill {
    pub(crate) logits: Vec<f32>,
    pub(crate) boundary_logits: Vec<f32>,
    pub(crate) boundary: Result<super::kv_cache::HybridKvSlotAnchor>,
    /// Host time spent assembling `boundary` after the forward.
    pub(crate) boundary_wall: std::time::Duration,
}

/// One slot's chunk in [`Qwen35Model::forward_gpu_last_logits_joint`].
pub(crate) struct JointPrefillLane<'a> {
    pub(crate) slot_id: SlotId,
    /// The lane's chunk, shared prefix rows included.
    pub(crate) tokens: &'a [u32],
    /// The chunk's `[4, rows]` axis-major positions.
    pub(crate) positions_flat: &'a [i32],
    /// Whether the chunk's leading rows are the forward's shared prefix.
    pub(crate) shares_prefix: bool,
    /// A cue fold in this chunk: the content rows before the stable prompt
    /// boundary, and the boundary's physical cursor.
    pub(crate) fold: Option<(usize, usize)>,
    /// Checkpoint storage the caller allocated for the fold before it chose
    /// it ([`HybridKvCache::boundary_anchor_image`]); `None`: the forward
    /// allocates it.
    pub(crate) image: Option<super::kv_cache::LaAnchorImage>,
}

/// What [`Qwen35Model::forward_gpu_last_logits_joint`] returns for a lane.
pub(crate) struct JointPrefillOutput {
    /// Logits of the lane's last row.
    pub(crate) logits: Vec<f32>,
    /// The stable-boundary checkpoint of a lane that folded its cue: the
    /// logits of its last content row, the slot state there, and the host
    /// time spent assembling it. The checkpoint is a result of its own: the
    /// forward has run and the slot holds both segments whether or not the
    /// checkpoint could be assembled.
    pub(crate) boundary: Option<(
        Vec<f32>,
        Result<super::kv_cache::HybridKvSlotAnchor>,
        std::time::Duration,
    )>,
    /// The forward row of the lane's first own (unshared) row.
    own_first: usize,
    /// Leading rows of the lane's chunk that are the shared prefix rows
    /// (forward rows `0..shared_rows`).
    shared_rows: usize,
}

impl JointPrefillOutput {
    /// The forward rows (the rows of the forward's capture) that hold the
    /// lane's rows `rows`, in order.
    pub(crate) fn forward_rows(&self, rows: std::ops::Range<usize>) -> Vec<std::ops::Range<usize>> {
        let mut runs = Vec::with_capacity(2);
        if rows.start < self.shared_rows {
            runs.push(rows.start..rows.end.min(self.shared_rows));
        }
        if rows.end > self.shared_rows {
            let own = rows.start.max(self.shared_rows);
            runs.push(
                self.own_first + (own - self.shared_rows)
                    ..self.own_first + (rows.end - self.shared_rows),
            );
        }
        runs
    }
}

/// One ADR-054 per-family calibration capture request (#300): read the
/// complete post-layer residual `hidden` (the exact tensor the
/// `residual_stream_post_layer` steering mutates at the layer-loop tail)
/// at `layer`, last sequence position, host-side f32. Prefill-only,
/// single-layer (NOT the whole-tree `LayerActivations` download — one
/// `[hidden]` row per pass); the output head is skipped
/// (`OutputHeadMode::EmbedLast`). Parity-pinned against
/// `LayerActivations::layer_outputs` at the same layer/position.
struct ResidualLayerCapture<'a> {
    layer: usize,
    out: &'a mut Vec<f32>,
}

/// Diagnostic captures retain both layer sides. DFlash captures stream only
/// selected outputs into the session's final backing after the same checked
/// capture boundaries, without accumulating diagnostic input/output Vecs.
enum ForwardCapture<'a> {
    Activations(&'a mut LayerActivations),
    DFlash(&'a mut DFlashCaptureSession),
}

impl ForwardCapture<'_> {
    fn is_target_layer(&self, layer: usize) -> bool {
        match self {
            Self::Activations(acts) => acts.is_target_layer(layer),
            Self::DFlash(session) => session.capture_index_for(layer).is_some(),
        }
    }

    fn captures_input(&self, layer: usize) -> bool {
        matches!(self, Self::Activations(acts) if acts.is_target_layer(layer))
    }
}

/// Pre-allocated decode buffers for `forward_gpu_greedy` (seq_len == 1).
///
/// All buffers have fixed shape `[1, hidden_size]` for single-token decode.
/// Reusing these across decode tokens eliminates ~80 Metal `newBuffer` calls
/// per token (2 per layer × 40 layers), saving ~1ms/token CPU overhead.
struct DecodeBuffers {
    /// Token embedding scratch: `[1, hidden_size]` F32 (CPU gather → upload here).
    /// Avoids one Metal `newBuffer` + `memcpy` per decode token for embedding.
    embed_buf: MlxBuffer,
    /// Per-layer scratch pair (ffn_input_buf, ffn_residual_buf).
    /// One pair per layer: `layer_scratch[i] = ([1,H], [1,H])`.
    /// These are safe to pre-allocate per-layer because each layer's
    /// fused_norm writes into layer_scratch[i].0/.1, then FFN reads
    /// only from layer_scratch[i].0 (and adds layer_scratch[i].1 as
    /// the residual).  With pipelined commit(), layer i+1's fused_norm
    /// writes into layer_scratch[i+1].0/.1 while layer i's FFN is
    /// still executing — these are DIFFERENT buffers, so no conflict.
    layer_scratch: Vec<(MlxBuffer, MlxBuffer)>,
    /// Output-head normed: `[1, hidden_size]` F32.
    norm_out_buf: MlxBuffer,
    /// Argmax output index: `[1]` U32.
    argmax_index_buf: MlxBuffer,
    /// Argmax output value: `[1]` F32.
    argmax_value_buf: MlxBuffer,
    /// Argmax params: `[1]` U32 (holds vocab_size).
    argmax_params_buf: MlxBuffer,
    /// Output norm params: `[2]` F32 (eps, hidden_size_f32).
    norm_params_buf: MlxBuffer,
    /// Logits scratch: `[1, vocab_size]` F32 — lm_head output.
    /// Pre-allocated to avoid ~600KB Metal `newBuffer` per decode token.
    logits_buf: MlxBuffer,
}

/// Cached GPU state for a single forward session (one generate call).
///
/// Weights are uploaded once at session start and reused across all decode
/// tokens. The ordinary path is keyed by the raw pointer of the
/// `Qwen35Model` and by the model's GGML routing policy, which the cache's
/// registry freezes (#729). Evidence-bearing models additionally bind the exact D2b
/// conversion receipt plus graph/routing configuration so address reuse or
/// an authority change cannot retain stale uploaded bytes. Since the serve
/// loop runs single-threaded, a `thread_local` RefCell is safe and avoids
/// making `MlxBuffer` `Send`.
struct ForwardGpuCache {
    /// Raw pointer of the model whose weights are cached.
    model_ptr: *const (),
    device: MlxDevice,
    registry: KernelRegistry,
    layer_weights: Vec<LayerWeightsGpu>,
    output_head: OutputHeadGpu,
    /// One bounded execution root, shared by target and drafter prepared MM.
    prepared_scratch: std::rc::Rc<super::prepared_scratch::ExecutionScratch>,
    /// Pre-allocated decode buffers (reused every decode token).
    decode_bufs: Option<DecodeBuffers>,
}

// SAFETY: the thread_local cache is only accessed on the thread that owns it.
// MlxBuffer is not Send but we never move the cache across thread boundaries.
unsafe impl Send for ForwardGpuCache {}

fn gpu_cache_matches_model(cache: &ForwardGpuCache, model: &Qwen35Model) -> bool {
    cache.model_ptr == model as *const _ as *const () && gpu_cache_policy_matches(cache, model)
}

/// The thread-local cache is keyed by model, and its registry carries that
/// model's frozen routing policy (#729). A cache whose registry was frozen
/// under another policy never serves this model, so no policy can leak
/// between models that share a thread, whatever their load order.
fn gpu_cache_policy_matches(cache: &ForwardGpuCache, model: &Qwen35Model) -> bool {
    cache.registry.ggml_routing_policy() == Some(&model.ggml_routing_policy)
}

/// A fresh registry for `model`'s GPU cache with its routing policy frozen.
fn new_model_registry(model: &Qwen35Model) -> Result<KernelRegistry> {
    let mut registry = KernelRegistry::new();
    registry
        .freeze_ggml_routing_policy(model.ggml_routing_policy)
        .map_err(|error| anyhow!("freeze Qwen GGML routing policy: {error}"))?;
    Ok(registry)
}

thread_local! {
    static GPU_CACHE: std::cell::RefCell<Option<ForwardGpuCache>> =
        std::cell::RefCell::new(None);
}

// ================================================================
// GPU layer weight containers — one GPU bundle per layer
// ================================================================

/// Per-layer GPU weight bundle.
enum LayerWeightsGpu {
    FullAttn {
        attn: FullAttnWeightsGpu,
        ffn: FfnWeightsGpu,
    },
    LinearAttn {
        attn: DeltaNetWeightsGpu,
        ffn: FfnWeightsGpu,
    },
}

enum FfnWeightsGpu {
    Dense(DenseFfnWeightsGpu),
    /// Quantized dense SwiGLU (production GGUF load path for 27B dense — no OOM).
    DenseQ(DenseFfnWeightsGpuQ),
    /// F32 MoE (unit-test / synthetic model path).
    Moe(MoeFfnWeightsGpu),
    /// Quantized MoE (production GGUF load path — no OOM).
    MoeQ(MoeFfnWeightsGpuQ),
}

/// Maximum native split tile over the cache's compatible raw weight products.
/// Native split_grid_row_tiles is at least one: Auto at M=1 and M=32 both
/// select Grid. A nonzero execution_scratch_bytes is always [splits,32,N]
/// F32, independent of M/dtype; larger Grid calls need the same bytes and
/// Serial/OnePass/one-split calls need zero.
fn prepared_execution_scratch_bytes(
    cfg: &Qwen35Config,
    layers: &[LayerWeightsGpu],
    head: &OutputHeadGpu,
) -> Result<usize> {
    use mlx_native::ops::repacked_gguf_mm::{
        repacked_gguf_mm_scratch_bytes, RepackedGgufMmExecution,
    };
    let mut maximum = 0;
    let mut include = |weight: &MlxBuffer, ggml_type: GgmlType, n: u32, k: u32| -> Result<()> {
        if weight.dtype() == DType::U8 && n % 64 == 0 && k % 256 == 0
            && matches!(ggml_type, GgmlType::Q4_K | GgmlType::Q6_K)
        {
            maximum = maximum.max(repacked_gguf_mm_scratch_bytes(
                n, k, ggml_type, 1, RepackedGgufMmExecution::Auto,
            )?);
        }
        Ok(())
    };
    let h = cfg.hidden_size;
    let q = cfg.num_attention_heads.checked_mul(cfg.head_dim)
        .context("prepared scratch attention Q geometry overflow")?;
    let kv = cfg.num_key_value_heads.checked_mul(cfg.head_dim)
        .context("prepared scratch attention KV geometry overflow")?;
    let linear_k = cfg.linear_num_key_heads.checked_mul(cfg.linear_key_head_dim)
        .context("prepared scratch linear K geometry overflow")?;
    let linear_v = cfg.linear_num_value_heads.checked_mul(cfg.linear_value_head_dim)
        .context("prepared scratch linear V geometry overflow")?;
    let qkv = linear_k.checked_mul(2).and_then(|k| k.checked_add(linear_v))
        .context("prepared scratch linear QKV geometry overflow")?;
    for layer in layers {
        let ffn = match layer {
            LayerWeightsGpu::FullAttn { attn, ffn } => {
                if let super::gpu_full_attn::FullAttnQGateWeightsGpu::Fused { weight, ggml_type } = &attn.q_gate {
                    include(weight, *ggml_type, q.checked_mul(2)
                        .context("prepared scratch fused Q/gate geometry overflow")?, h)?;
                }
                include(&attn.wk, attn.wk_ggml_type, kv, h)?;
                include(&attn.wv, attn.wv_ggml_type, kv, h)?;
                include(&attn.wo, attn.wo_ggml_type, h, q)?;
                ffn
            }
            LayerWeightsGpu::LinearAttn { attn, ffn } => {
                include(&attn.attn_qkv, attn.attn_qkv_ggml_type, qkv, h)?;
                include(&attn.attn_gate, attn.attn_gate_ggml_type, linear_v, h)?;
                include(&attn.ssm_out, attn.ssm_out_ggml_type, h, linear_v)?;
                if attn.ssm_alpha_ggml_type == attn.ssm_beta_ggml_type
                    && attn.ssm_beta.dtype() == DType::U8
                {
                    let ab = cfg.linear_num_value_heads.checked_mul(2)
                        .and_then(|n| n.checked_add(63)).map(|n| n / 64 * 64)
                        .context("prepared scratch alpha/beta geometry overflow")?;
                    include(&attn.ssm_alpha, attn.ssm_alpha_ggml_type, ab, h)?;
                }
                ffn
            }
        };
        if let FfnWeightsGpu::DenseQ(ffn) = ffn {
            include(&ffn.gate_q, ffn.ggml_type_gate, ffn.intermediate_size, ffn.hidden_size)?;
            include(&ffn.up_q, ffn.ggml_type_up, ffn.intermediate_size, ffn.hidden_size)?;
            include(&ffn.down_q, ffn.ggml_type_down, ffn.hidden_size, ffn.intermediate_size)?;
        }
    }
    include(&head.lm_head, head.lm_head_ggml_type, cfg.vocab_size, h)?;
    Ok(maximum)
}

// ================================================================
// ADR-015 iter30: per-quant-class chain_n default
// ================================================================

/// Quant-class arm tag for the iter30 `chain_n` lookup table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FfnQuantArm {
    /// Quantized dense FFN (DenseQ).
    DenseQ,
    /// Quantized MoE FFN (MoeQ).
    MoeQ,
    /// Non-quantized arm (Dense F32, F32-MoE, BF16) or empty model.
    Other,
}

/// Pure lookup function — does NOT touch GPU buffers, easy to unit-test.
///
/// Decision matrix (iter26 N-curve + iter27 GPU TS + iter29 capture wall;
/// iter45-RESUMED N-curve recapture on coherent baseline 2026-04-29;
/// iter51 small deferred chain_n promotions 2026-04-29):
///
///   - DenseQ + Q4_K (any K-quant Q4_K subtype):       cn = 4
///   - DenseQ + Q4_0 (27b-dwq46 dense blocks):         cn = 4  (iter51)
///   - MoeQ   + Q4_K:                                  cn = 2
///   - MoeQ   + Q4_0 (DWQ46/DWQ48 production blocks):  cn = 2  (iter45-RESUMED)
///   - MoeQ   + Q5_K (apex MoE):                       cn = 2  (iter51)
///   - MoeQ   + Q6_K (super-block):                    cn = 1  (apex flat-negative)
///   - any other (F32/BF16/F16/Q8_0/I16, etc.):        cn = 1
///
/// **iter45-RESUMED (2026-04-29) Q4_0 MoE arm rationale.**  iter47 surfaced
/// that DWQ46 / DWQ48 fixtures store expert/projection blocks as Q4_0 —
/// the previous catch-all `_ => 1` arm caused dwq46 to run at cn=1 (40
/// layer CBs/decode token), measured 0.9439× vs the peer on coherent baseline.
/// iter45-RESUMED 5-trial cold-process N-curve [1,2,4,8,20] × NGEN=256
/// measured cn=2 wins at 1.0114× (+6.75pp vs cn=1) for dwq46 35B-MoE.
/// Phase 5 gate PASS: ≥1pp gain on primary fixture, ≥0pp on apex / 27b /
/// gemma (apex Q5_K and 27b DenseQ Q4_0 are unaffected by this MoE Q4_0
/// arm; gemma uses forward_mlx).  iter47 evidence base committed
/// 2026-04-29 in /tmp/adr015-iter45/bench/N-curve-summary-20260429T190141Z.tsv.
///
/// `cfg_is_moe` is the cross-check from `cfg.moe.is_some()` — if it
/// disagrees with `arm`, fall through to cn=1 (defensive against
/// mid-loaded mismatched configs).
fn chain_n_for(
    arm: FfnQuantArm,
    quant: Option<mlx_native::ops::quantized_matmul_ggml::GgmlType>,
    cfg_is_moe: bool,
) -> usize {
    use mlx_native::ops::quantized_matmul_ggml::GgmlType;
    match (arm, quant) {
        (FfnQuantArm::DenseQ, Some(GgmlType::Q4_K)) if !cfg_is_moe => 4,
        // iter51: 27b-dwq46 stores dense Q4_0; iter45-RESUMED N-curve cn=4 wins
        // (+0.70pp vs cn=1 catch-all; ties cn=8).  Promoted in iter51 (small
        // deferred chain_n promotion) once gemma fix at iter50 cleared all 4
        // fixtures past the parity gate; remaining lever is "maximize lead".
        (FfnQuantArm::DenseQ, Some(GgmlType::Q4_0)) if !cfg_is_moe => 4,
        (FfnQuantArm::MoeQ, Some(GgmlType::Q4_K)) if cfg_is_moe => 2,
        // iter45-RESUMED: DWQ46/DWQ48 store as Q4_0; cn=2 measured optimum (+6.75pp on dwq46).
        (FfnQuantArm::MoeQ, Some(GgmlType::Q4_0)) if cfg_is_moe => 2,
        // iter51: apex Q5_K MoE — iter45-RESUMED N-curve cn=2 wins (+1.47pp vs
        // cn=1).  Sister-fixture deferral lifted in iter51 once all 4 fixtures
        // pass parity gate; remaining lever is "maximize lead".
        (FfnQuantArm::MoeQ, Some(GgmlType::Q5_K)) if cfg_is_moe => 2,
        (FfnQuantArm::MoeQ, Some(GgmlType::Q6_K)) if cfg_is_moe => 1,
        // Any other quant class, F32-arm, or arm/cfg mismatch → conservative cn=1.
        _ => 1,
    }
}

/// Lookup table for the autodefault `HF2Q_PARTIAL_CHAIN_N` value when the
/// env var is unset.  Inputs are derived from layer 0 of the loaded model.
///
/// HF2Q_PARTIAL_CHAIN_N (any N≥1) overrides this table.  HF2Q_PARTIAL_CHAIN_LEGACY=1
/// forces cn=1 unconditionally (forensic A/B).
fn default_chain_n(cfg: &Qwen35Config, layer_weights_gpu: &[LayerWeightsGpu]) -> usize {
    // Find the first layer with a quantized FFN — this fixture's quant class.
    // Mixed-arch (e.g. some layers MoeQ, others DenseQ) is not a production
    // shape on Qwen3.5/3.6; if encountered, layer 0 wins and the rest follow.
    let first_quant_ffn = layer_weights_gpu.iter().find_map(|lg| {
        let ffn = match lg {
            LayerWeightsGpu::FullAttn { ffn, .. } | LayerWeightsGpu::LinearAttn { ffn, .. } => ffn,
        };
        match ffn {
            FfnWeightsGpu::DenseQ(w) => Some((FfnQuantArm::DenseQ, Some(w.ggml_type_gate))),
            FfnWeightsGpu::MoeQ(w) => Some((FfnQuantArm::MoeQ, Some(w.ggml_type_gate))),
            _ => None,
        }
    });

    let (arm, quant) = first_quant_ffn.unwrap_or((FfnQuantArm::Other, None));
    chain_n_for(arm, quant, cfg.moe.is_some())
}

// ================================================================
// GPU output norm weight container
// ================================================================

struct OutputHeadGpu {
    norm_w: MlxBuffer,
    /// Exact GGUF head bytes: dedicated `output.weight`, or the shared
    /// `token_embd.weight` allocation when the artifact declares tying by
    /// omitting a dedicated output tensor.
    lm_head: MlxBuffer,
    /// GGML type recorded in the GGUF tensor directory.  Never inferred from
    /// `DType::U8`: all block quants share that Metal storage dtype.
    lm_head_ggml_type: GgmlType,
    /// Load-once prepared planes of the head for the joint target step,
    /// shared by every row count and dropped with it.
    prepared_m32: super::prepared_projection::Planes,
}

// ================================================================
// GPU embedding + output-head helpers
// ================================================================

/// Descriptor-only direct-gather admission shared by hosted preflight and
/// the runtime buffer boundary.
pub(crate) fn validate_native_embedding_descriptor(
    name: &str,
    kind: GgmlType,
    rows: usize,
    cols: usize,
    byte_len: usize,
) -> Result<()> {
    let capability = mlx_native::ggml_capability(mlx_native::GgmlCapabilityRequest {
        schema_version: mlx_native::GGML_CAPABILITY_SCHEMA_VERSION,
        invocation: mlx_native::GgmlInvocation::EmbeddingGather {
            n_tokens: 1,
            vocab_size: u32::try_from(rows).with_context(|| {
                format!("native {name} row count exceeds capability dimensions")
            })?,
            embed_dim: u32::try_from(cols).with_context(|| {
                format!("native {name} column count exceeds capability dimensions")
            })?,
        },
        ggml_type: kind,
        workload: mlx_native::GgmlWorkloadClass::Embedding,
        routing: mlx_native::GgmlRoutingPolicy::default(),
    });
    ensure!(
        capability.executable,
        "native {name} uses unsupported direct-gather type {:?}: {}",
        kind,
        capability.diagnostic
    );
    ensure!(
        byte_len as u64 == capability.minimum_weight_buffer_bytes,
        "native {name} type {kind:?} shape [{rows}, {cols}] requires exactly {} logical bytes, got {byte_len}",
        capability.minimum_weight_buffer_bytes
    );
    Ok(())
}

pub(super) fn ensure_native_embedding_admitted(native: &MlxQWeight) -> Result<()> {
    ensure!(
        native.affine.is_none(),
        "native token_embd.weight carries affine metadata instead of exact GGUF blocks"
    );
    validate_native_embedding_descriptor(
        "token_embd.weight",
        native.info.ggml_dtype,
        native.info.rows,
        native.info.cols,
        native.buffer.data_byte_len(),
    )?;
    let expected_dtype = match native.info.ggml_dtype {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::BF16 => DType::BF16,
        _ => DType::U8,
    };
    ensure!(
        native.buffer.dtype() == expected_dtype,
        "native token_embd.weight type {:?} requires {:?} storage, got {:?}",
        native.info.ggml_dtype,
        expected_dtype,
        native.buffer.dtype()
    );
    Ok(())
}

/// Gather token embeddings into a caller-owned F32 GPU buffer.
///
/// GGUF-backed production models dispatch directly against their exact native
/// embedding table. Synthetic/lazy F32 models retain the CPU gather used by
/// their fixtures. No quantized table is expanded or re-encoded here.
#[allow(clippy::too_many_arguments)]
pub(super) fn embed_tokens_gpu_into(
    tokens: &[u32],
    token_embd: &[f32],
    token_embd_native: Option<&MlxQWeight>,
    vocab_size: u32,
    hidden_size: u32,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    output: &mut MlxBuffer,
) -> Result<()> {
    ensure!(!tokens.is_empty(), "embedding tokens must not be empty");
    let hidden = hidden_size as usize;
    ensure!(hidden > 0, "embedding hidden_size must be positive");
    ensure!(
        output.dtype() == DType::F32 && output.element_count() == tokens.len() * hidden,
        "embedding output must be exact F32 [{}, {}], got {:?} with {} elements",
        tokens.len(),
        hidden,
        output.dtype(),
        output.element_count()
    );

    if let Some(native) = token_embd_native {
        ensure!(
            native.affine.is_none(),
            "native token embedding cannot use affine matmul metadata"
        );
        ensure!(
            native.info.cols == hidden,
            "native token_embd cols {} != hidden_size {hidden}",
            native.info.cols
        );
        let mut ids = device
            .alloc_buffer(tokens.len() * 4, DType::U32, vec![tokens.len()])
            .map_err(|e| anyhow!("allocate native embedding token IDs: {e}"))?;
        ids.as_mut_slice::<u32>()
            .map_err(|e| anyhow!("map native embedding token IDs: {e}"))?
            .copy_from_slice(tokens);
        let mut enc = device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("native token embedding encoder")?;
        crate::inference::native_codecs::gather_embedding(
            &mut enc,
            registry,
            device,
            native.info.ggml_dtype,
            &native.buffer,
            [native.info.rows, hidden],
            &ids,
            output,
            tokens.len(),
            mlx_native::ops::ActivationPrecision::F32,
        )?;
        super::carry_memory::keep_operand(&ids);
        // The consuming Qwen/MTP forward is submitted to the same Metal
        // command queue, so normal retained-reference command buffers need
        // no host wait here: queue order is the dependency boundary and the
        // returned output remains live in the caller. Optional unretained
        // mode cannot let the local ID buffer drop before completion, so it
        // deliberately keeps the synchronous boundary.
        if std::env::var("MLX_UNRETAINED_REFS").as_deref() == Ok("1") {
            enc.commit_and_wait_labeled("qwen35.embedding.native")
                .context("native embedding completion")?;
        } else {
            enc.commit_labeled("qwen35.embedding.native");
            super::encoder_stage::retain_submitted(enc, "qwen35.embedding.native");
        }
        return Ok(());
    }

    ensure!(
        token_embd.len() % hidden == 0,
        "F32 token embedding length {} not divisible by hidden_size {hidden}",
        token_embd.len()
    );
    let embed_vocab = if hidden_size > 0 {
        (token_embd.len() / hidden) as u32
    } else {
        vocab_size
    };
    let cpu = embed_tokens(tokens, token_embd, embed_vocab, hidden_size);
    upload_f32_into(&cpu, output).context("upload synthetic F32 embedding rows")
}

/// Gather a fixed-width target tile from GPU-produced token IDs. The caller
/// retains `token_ids` through the consuming target command; queue order is
/// the dependency boundary, so this path performs no host wait or readback.
pub(super) fn embed_token_ids_gpu_into(
    token_ids: &MlxBuffer,
    token_embd_native: Option<&MlxQWeight>,
    hidden_size: u32,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    output: &mut MlxBuffer,
) -> Result<()> {
    let native = token_embd_native
        .context("GPU-produced Qwen token IDs require an exact native embedding table")?;
    let tokens = token_ids.element_count();
    let hidden = hidden_size as usize;
    ensure!(
        tokens > 0 && token_ids.dtype() == DType::U32,
        "GPU-produced embedding token IDs must be a non-empty U32 buffer"
    );
    ensure!(
        output.dtype() == DType::F32 && output.element_count() == tokens * hidden,
        "GPU-produced embedding output must be exact F32 [{tokens}, {hidden}]"
    );
    ensure!(
        native.affine.is_none() && native.info.cols == hidden,
        "GPU-produced embedding requires an exact native table with {hidden} columns"
    );
    let mut enc = device
        .command_encoder()
        .map(crate::inference::native_observation::encoder)
        .context("GPU-produced Qwen token embedding encoder")?;
    crate::inference::native_codecs::gather_embedding(
        &mut enc,
        registry,
        device,
        native.info.ggml_dtype,
        &native.buffer,
        [native.info.rows, hidden],
        token_ids,
        output,
        tokens,
        mlx_native::ops::ActivationPrecision::F32,
    )?;
    enc.commit_labeled("qwen35.embedding.gpu_token_ids");
    super::encoder_stage::retain_submitted(enc, "qwen35.embedding.gpu_token_ids");
    Ok(())
}

/// Gather token embeddings to a fresh `[seq_len, hidden_size]` F32 buffer.
#[allow(clippy::too_many_arguments)]
fn embed_tokens_gpu(
    tokens: &[u32],
    token_embd: &[f32],
    token_embd_native: Option<&MlxQWeight>,
    vocab_size: u32,
    hidden_size: u32,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
) -> Result<MlxBuffer> {
    let bytes = tokens
        .len()
        .checked_mul(hidden_size as usize)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| anyhow!("embedding output byte length overflow"))?;
    let mut output = if tokens.len() == 1 {
        super::decode_pool::pooled_alloc_buffer(
            device,
            bytes,
            DType::F32,
            vec![tokens.len(), hidden_size as usize],
        )
        .map_err(|e| anyhow!("allocate pooled embedding output: {e}"))?
    } else {
        device
            .alloc_buffer(bytes, DType::F32, vec![tokens.len(), hidden_size as usize])
            .map_err(|e| anyhow!("allocate embedding output: {e}"))?
    };
    embed_tokens_gpu_into(
        tokens,
        token_embd,
        token_embd_native,
        vocab_size,
        hidden_size,
        device,
        registry,
        &mut output,
    )?;
    Ok(output)
}

/// Soft-token-aware variant of [`embed_tokens_gpu`].
///
/// ADR-005 Phase 4 Wedge-4a (2026-05-01).  Performs the standard CPU
/// gather + upload like `embed_tokens_gpu`, but for any prompt position
/// `p` that lies within a `SoftTokenInjection.range`, the per-token row
/// is OVERWRITTEN by the corresponding row of the override `MlxBuffer`
/// before upload.  The placeholder token id at `tokens[p]` is ignored at
/// those positions — the override fully replaces the embedding-table
/// lookup, mirroring the Gemma path's contract documented at
/// `crate::serve::forward_prefill::SoftTokenInjection`.
///
/// Override rows are read from the supplied `embeddings` buffer via
/// `MlxBuffer::as_slice::<f32>()`; this is a CPU-side read of the
/// override-row bytes, then a single `upload_f32` once the full
/// `[seq_len, hidden_size]` row matrix is materialized.  The Gemma
/// path uses an on-GPU `dispatch_copy_f32` because its embed step runs
/// in the per-token GPU session loop; the qwen35 forward does the
/// embed CPU-side as a single batch upload, so the override is most
/// natural to apply at the CPU stage too.
///
/// **Pre-scaling contract.** Qwen3.5/3.6 does NOT scale the embedding-
/// table lookup by `sqrt(hidden_size)` (only Gemma does — see
/// `forward_prefill.rs::SoftTokenInjection` doc).  The override rows
/// are therefore copied VERBATIM, identical to the no-scale path.
///
/// # Errors
///
/// * Any `SoftTokenInjection.range` extends past `tokens.len()`.
/// * Two `SoftTokenInjection` ranges overlap (ambiguous override).
/// * Any `SoftTokenInjection.embeddings.byte_len()` is too small for
///   `range.len() * hidden_size * 4`.
/// * The override buffer is not F32 (caller contract — overrides come
///   from a vision projector that already emits F32 rows).
fn embed_tokens_gpu_with_soft_tokens(
    tokens: &[u32],
    token_embd: &[f32],
    token_embd_native: Option<&MlxQWeight>,
    vocab_size: u32,
    hidden_size: u32,
    soft_tokens: &[crate::serve::forward_prefill::SoftTokenInjection<'_>],
    device: &MlxDevice,
    registry: &mut KernelRegistry,
) -> Result<MlxBuffer> {
    let seq_len = tokens.len();
    let h = hidden_size as usize;

    // Validate soft-token ranges + embedding sizes upfront so we fail
    // before the (expensive) embed gather + upload.  Mirrors the Gemma
    // path's pre-flight at `forward_prefill.rs:152-186`.
    for (i, st) in soft_tokens.iter().enumerate() {
        if st.range.end > seq_len {
            anyhow::bail!(
                "embed_tokens_gpu_with_soft_tokens: soft_tokens[{}].range {:?} extends past tokens.len()={}",
                i, st.range, seq_len
            );
        }
        if st.range.start >= st.range.end {
            anyhow::bail!(
                "embed_tokens_gpu_with_soft_tokens: soft_tokens[{}].range {:?} is empty or reversed",
                i, st.range
            );
        }
        let needed_bytes = st.range.len() * h * 4;
        if st.embeddings.byte_len() < needed_bytes {
            anyhow::bail!(
                "embed_tokens_gpu_with_soft_tokens: soft_tokens[{}].embeddings byte_len={} < required {} \
                 ({} positions × {} hidden × 4 bytes)",
                i, st.embeddings.byte_len(), needed_bytes, st.range.len(), h
            );
        }
    }
    // Reject overlapping ranges (ambiguous which embedding wins).
    for i in 0..soft_tokens.len() {
        for j in (i + 1)..soft_tokens.len() {
            let a = &soft_tokens[i].range;
            let b = &soft_tokens[j].range;
            if a.start < b.end && b.start < a.end {
                anyhow::bail!(
                    "embed_tokens_gpu_with_soft_tokens: soft_tokens ranges overlap — [{}]={:?} vs [{}]={:?}",
                    i, a, j, b
                );
            }
        }
    }

    let output = embed_tokens_gpu(
        tokens,
        token_embd,
        token_embd_native,
        vocab_size,
        hidden_size,
        device,
        registry,
    )?;
    let mut enc = device
        .command_encoder().map(crate::inference::native_observation::encoder)
        .context("soft-token embedding overwrite encoder")?;
    for st in soft_tokens {
        ensure!(
            st.embeddings.dtype() == DType::F32,
            "soft-token embeddings must be F32, got {:?}",
            st.embeddings.dtype()
        );
        dispatch_copy_f32(
            &mut enc,
            registry,
            device.metal_device(),
            st.embeddings,
            &output,
            0,
            st.range.start * h,
            st.range.len() * h,
        )
        .with_context(|| format!("copy soft-token range {:?}", st.range))?;
    }
    enc.commit_and_wait_labeled("qwen35.embedding.soft_tokens")
        .context("soft-token embedding overwrite completion")?;
    Ok(output)
}

/// Apply the final output head on the GPU.
///
/// 1. RMSNorm(`hidden`, `norm_w`, eps) → `normed`  [seq, H]
/// 2. `normed` @ `lm_head^T` → logits             [seq, vocab]
///
/// Returns logits as `Vec<f32>` (downloaded from GPU).
///
/// Standalone (non-fused) wrapper — opens its own encoder and issues a
/// terminal `commit_and_wait`. ADR-019 Phase 1 callers that want to fold
/// the prior layer's FFN-terminal CB into the same command buffer call
/// [`apply_output_head_gpu_into`] directly with `caller_enc = Some(...)`.
fn apply_output_head_gpu(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
) -> Result<Vec<f32>> {
    apply_output_head_gpu_into(
        None,
        device,
        registry,
        hidden,
        head,
        seq_len,
        hidden_size,
        vocab_size,
        eps,
    )
}

/// Caller-driven single-CB output head (RMSNorm + lm_head projection).
///
/// ADR-019 Phase 1 — output-head + last-layer fusion (lowest-risk first).
///
/// When `caller_enc = Some(enc)`, output_norm and the lm_head projection
/// are encoded into the caller's command buffer with an intra-CB
/// `memory_barrier` between them (RAW: lm_head reads `normed`).  The
/// terminal `commit_and_wait_labeled("output_head.fused_norm_lm_head")`
/// drains BOTH the output-head dispatches AND any prior dispatches the
/// caller had encoded into `enc` (the last-layer FFN K-boundary, in the
/// Phase 1 fusion).  This drops one `commit_and_wait` per prefill
/// (AC-P5: pp80 sync_count 6 → 5).
///
/// When `caller_enc = None`, this opens its own encoder and matches the
/// pre-Phase-1 2-encoder shape (output_norm `commit()` + lm_head
/// `commit_and_wait()`) — used by `OutputHeadMode::All` (full-logits
/// prefill, which currently has no holdable upstream encoder) and by
/// the diagnostic-fallback path when `forward_gpu_impl` cannot satisfy
/// the fusion eligibility predicate.
///
/// F-fence preservation (per ADR-019 §"Risk Register"):
/// - F1 (persistent compute encoder per CB): preserved — fusion only
///   widens the existing CB, the encoder remains persistent within it.
/// - F2 (iter58b residency-rescission): preserved — `normed` is a
///   pooled scratch whose Drop runs after the function returns, i.e.
///   AFTER `commit_and_wait` has drained Metal; pool reset for the
///   final layer is skipped by the caller when fusion is engaged.
/// - F6 (output-head argmax CPU read): preserved — terminal
///   `commit_and_wait` precedes the `download_f32` host read.
fn apply_output_head_gpu_into(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
) -> Result<Vec<f32>> {
    let logits_buf = apply_output_head_gpu_into_buf(
        caller_enc,
        device,
        registry,
        hidden,
        head,
        seq_len,
        hidden_size,
        vocab_size,
        eps,
    )?;
    download_f32(&logits_buf).context("download logits")
}

fn apply_output_head_gpu_with_nextn_hidden(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
) -> Result<(Vec<f32>, MlxBuffer)> {
    let (logits, normed) = apply_output_head_gpu_into_buf_and_normed(
        None,
        device,
        registry,
        hidden,
        head,
        seq_len,
        hidden_size,
        vocab_size,
        eps,
        true,
    )?;
    Ok((
        download_f32(&logits).context("download nextn logits")?,
        normed,
    ))
}

/// Same as [`apply_output_head_gpu_into`] but returns the post-commit GPU
/// logits `MlxBuffer` instead of a downloaded `Vec<f32>`.
///
/// ADR-005 iter-25: split out so the GPU top-K sampling path can read the
/// same buffer with a downstream kernel (`mlx_native::ops::top_k`) without
/// paying the ~600 KB / ~250 µs vocab download. The original
/// `apply_output_head_gpu_into` becomes a thin wrapper that downloads the
/// buffer for callers that still want full F32 logits on host (full-logits
/// prefill, sampling-mode decode without GPU top-K, embed paths, etc.).
///
/// All invariants of the original function are preserved here:
///   - Pooled `normed` / `params` allocation (iter58b residency anchor).
///   - Encoder hand-off with intra-CB `memory_barrier` between RMSNorm
///     and lm_head (replaces legacy CB boundaries).
///   - Phase-1 fusion barrier when `caller_enc = Some(_)` (RAW barrier
///     against the prior layer's FFN-terminal write to `hidden`).
///   - Q4 lm_head matmul (matches the greedy-decode head path).
///   - Optional dump_layer_n / dump_bisect dumps run AFTER the terminal
///     `commit_and_wait` (the dump path requires a settled `normed`).
fn apply_output_head_gpu_into_buf(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
) -> Result<MlxBuffer> {
    let (logits, _normed) = apply_output_head_gpu_into_buf_and_normed(
        caller_enc,
        device,
        registry,
        hidden,
        head,
        seq_len,
        hidden_size,
        vocab_size,
        eps,
        false,
    )?;
    Ok(logits)
}

/// Output-head pipeline retaining the already-computed post-RMSNorm rows.
/// Speculative verification consumes these rows as target `h_nextn`; keeping
/// them here avoids a duplicate norm dispatch and command-buffer round trip.
fn apply_output_head_gpu_into_buf_and_normed(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
    durable_normed: bool,
) -> Result<(MlxBuffer, MlxBuffer)> {
    // Encode the output head (RMSNorm + lm_head) into the encoder, but
    // do NOT commit. We commit-and-wait below before the optional dumps.
    let (mut enc, normed, logits_buf) = encode_output_head_into_encoder(
        caller_enc,
        device,
        registry,
        hidden,
        head,
        seq_len,
        hidden_size,
        vocab_size,
        eps,
        durable_normed,
    )?;

    // Terminal commit_and_wait — drains output_head dispatches AND, in
    // the Phase 1 fusion, the caller's last-layer FFN dispatches.  F6
    // (output-head host read) preserved — `download_f32` runs after.
    let fused_label = enc.is_carried_from_fused_caller();
    let label = if fused_label {
        "output_head.fused_norm_lm_head_with_layer_ffn"
    } else {
        "output_head.fused_norm_lm_head"
    };
    enc.commit_and_wait_labeled(label)
        .context("commit output_head fused norm+lm_head")?;

    // Optional: dump output-norm stats to stderr.
    if dump_layer_n().is_some() {
        dump_hidden_stats("output_norm", &normed, seq_len, hidden_size);
    }
    // ADR-015 iter61a-3: per-op bisection dump for output_norm (the last
    // residual-stream value entering lm_head).  No layer index — always-on.
    if super::dump_bisect::is_enabled() {
        super::dump_bisect::dump(
            super::dump_bisect::current_step().saturating_sub(1),
            None,
            "output_norm",
            &normed,
            &[seq_len as usize, hidden_size as usize],
            device,
        );
    }

    Ok((logits_buf, normed))
}

/// Wrap the borrowed encoder with a tag indicating whether it was
/// supplied by the Phase-1 fused caller (changes the commit label only).
struct OutputHeadEncoder {
    enc: mlx_native::CommandEncoder,
    fused: bool,
}

impl OutputHeadEncoder {
    fn is_carried_from_fused_caller(&self) -> bool {
        self.fused
    }
    fn commit_and_wait_labeled(&mut self, label: &str) -> Result<()> {
        let waited = context_output_head_commit(self.enc.commit_and_wait_labeled(label), label);
        waited
    }
}

fn context_output_head_commit(
    result: std::result::Result<(), mlx_native::MlxError>,
    label: &str,
) -> Result<()> {
    result.with_context(|| format!("commit {label}"))
}

/// Encode the output-head pipeline (output_norm RMSNorm + Q4 lm_head
/// matmul) into a single encoder WITHOUT committing.
///
/// Returns the encoder (still open), the `normed` buffer (pooled for ordinary
/// output heads, durable when a speculative caller retains `h_nextn`),
/// and the device-allocated `logits_buf`.
///
/// ADR-005 iter-25 split: `apply_output_head_gpu_into_buf` calls this
/// then commits + dumps; `apply_output_head_gpu_into_topk` calls this,
/// extends the encoder with a `top_k_f32` dispatch, and commits ONCE
/// (collapsing what was previously two commit_and_waits into one — each
/// commit_and_wait costs a few-hundred-µs RTT on Apple Silicon, which
/// was undoing the entire ~700 µs saving from skipping the CPU partial
/// sort if naively cascaded).
fn encode_output_head_into_encoder(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
    durable_normed: bool,
) -> Result<(OutputHeadEncoder, MlxBuffer, MlxBuffer)> {
    // ---- Allocate normed + norm-params (pooled per ADR-015 iter14) ----
    //
    // Pooled allocation provides the iter58b lifecycle anchor under
    // `MLX_UNRETAINED_REFS=1`: the pool's `in_use` ARC keeps these
    // buffers resident through the eventual `commit_and_wait`.  Both
    // are released by the next `reset_decode_pool` / `reset_for_prefill_chunk`,
    // which the caller defers past this function for the fused path.
    let normed = if durable_normed {
        device
            .alloc_buffer(
                (seq_len * hidden_size) as usize * 4,
                DType::F32,
                vec![seq_len as usize, hidden_size as usize],
            )
            .map_err(|e| anyhow!("alloc durable nextn normed: {e}"))?
    } else {
        super::decode_pool::pooled_alloc_buffer(
            device,
            (seq_len * hidden_size) as usize * 4,
            DType::F32,
            vec![seq_len as usize, hidden_size as usize],
        )
        .map_err(|e| anyhow!("alloc normed: {e}"))?
    };
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc norm params: {e}"))?;
    {
        let s = params.as_mut_slice::<f32>().map_err(|e| anyhow!("{e}"))?;
        s[0] = eps;
        s[1] = hidden_size as f32;
    }

    // ---- Acquire encoder: caller-supplied (fused) or fresh (standalone) ----
    let fused = caller_enc.is_some();
    let mut enc = match caller_enc {
        Some(e) => e,
        None => device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("enc output_head.fused_norm_lm_head")?,
    };

    // 2026-05-03 — RAW barrier: rms_norm reads `hidden`, which in the FUSED
    // path was JUST written by the LAST layer's MoeQ/DenseQ FFN-terminal
    // dispatch into the SAME caller-supplied encoder. ADR-019 Phase 1
    // (commit 8012e63) shipped the encoder hand-off WITHOUT this barrier;
    // Apple's MTLDispatchTypeConcurrent then reorders rms_norm ahead of (or
    // overlapping with) the FFN write, so rms_norm sees stale or partially-
    // updated `hidden` bytes. Empirically (5x cold-process logit dump on
    // qwen3.6-35B-A3B-dwq48 wedding-cake greedy temp=0): pre-fix produced
    // {31248, 31248, 1206, 31248, 31248} with logits 32.4 / 31.7 / 18.2 /
    // 22.3 / 33.8 — argmax flip + wide logit spread = the residual
    // non-determinism after Phase-2 (use_fused_stage_ab) is also disabled.
    //
    // The standalone (caller_enc=None) path doesn't need this barrier:
    // the previous FFN commit closed its CB before this function's fresh
    // encoder opens, so `hidden` is GPU-visible by Metal-queue ordering.
    if fused {
        enc.memory_barrier();
    }

    // Stage 1: output_norm → normed.
    rms_norm::dispatch_rms_norm(
        &mut enc,
        registry,
        device.metal_device(),
        hidden,
        &head.norm_w,
        &normed,
        &params,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm output")?;
    // RAW barrier: lm_head reads `normed` written above. Replaces the
    // legacy CB boundary (output_norm `enc.commit()` + new lm_head
    // encoder).  Identical pattern to the decode-greedy single-CB path
    // at `apply_output_head_gpu_greedy_into` lines 884-916.
    enc.memory_barrier();

    // Stage 2: native/exact lm_head projection → logits_buf (device-allocated, NOT
    // pooled — see `apply_linear_projection_f32` doc-comment for the
    // bucket-rounding rationale).  The returned buffer is owned and
    // outlives the encoder commit below.
    //
    // The dispatch type comes from the model weight itself. GGUF-backed
    // models use the conversion-emitted GGML type (Q6_K for Qwen3.8);
    // synthetic or explicit replacements stay F32. Greedy, sampled,
    // prefill-last, and MTP consumers therefore share one representation.
    let logits_buf = apply_linear_projection_f32_with_ggml_type(
        &mut enc,
        registry,
        device,
        &normed,
        &head.lm_head,
        head.lm_head_ggml_type,
        seq_len,
        hidden_size,
        vocab_size,
    )
    .context("lm_head projection")?;

    Ok((OutputHeadEncoder { enc, fused }, normed, logits_buf))
}

/// Apply the final output head only to the last prefill row.
///
/// Generation samples from the final prompt position only, so materializing
/// `[seq_len, vocab]` logits is unnecessary for normal prefill.  At 4096 tokens
/// and Qwen3.6's 248k vocab that full buffer is ~4 GB.  This path takes a
/// zero-copy Metal slice view of the final hidden row and reuses the same
/// output-head implementation with `seq_len=1`, returning `[vocab]` logits.
///
/// ADR-019 Phase 1: when `caller_enc = Some(enc)`, the output-head
/// dispatches are folded into the caller's still-open command buffer
/// (the last-layer FFN-terminal CB), saving one `commit_and_wait` per
/// prefill (AC-P5: pp80 sync_count 6 → 5).
fn apply_output_head_gpu_last(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
) -> Result<Vec<f32>> {
    anyhow::ensure!(seq_len > 0, "apply_output_head_gpu_last: empty sequence");
    let byte_offset = ((seq_len as u64 - 1) * hidden_size as u64) * 4;
    let last_hidden = hidden.slice_view(byte_offset, hidden_size as usize);
    apply_output_head_gpu_into(
        caller_enc,
        device,
        registry,
        &last_hidden,
        head,
        1,
        hidden_size,
        vocab_size,
        eps,
    )
}

/// Apply output RMSNorm to every verifier row, but project only the final row
/// through the vocabulary head. Qwen3.5/3.8 MTP consumes this normalized
/// residual stream (`h_nextn`); returning the pre-norm residual silently
/// changes the draft model's input distribution.
///
/// Keeping the projection at one row preserves the normal prefill memory
/// contract: this never materializes `[seq_len, vocab_size]` logits.
fn apply_output_head_gpu_last_with_nextn_hidden(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
) -> Result<(Vec<f32>, MlxBuffer)> {
    anyhow::ensure!(
        seq_len > 0,
        "apply_output_head_gpu_last_with_nextn_hidden: empty sequence"
    );

    // Returned to the speculative state and retained across decode-pool
    // resets, so this must not come from the per-token pooled arena.
    let normed = device
        .alloc_buffer(
            (seq_len * hidden_size) as usize * 4,
            DType::F32,
            vec![seq_len as usize, hidden_size as usize],
        )
        .map_err(|e| anyhow!("alloc durable nextn hidden: {e}"))?;
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc nextn norm params: {e}"))?;
    {
        let values = params.as_mut_slice::<f32>().map_err(|e| anyhow!("{e}"))?;
        values[0] = eps;
        values[1] = hidden_size as f32;
    }

    let fused = caller_enc.is_some();
    let mut enc = match caller_enc {
        Some(enc) => enc,
        None => device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("enc output_head.nextn_norm_last_lm_head")?,
    };
    if fused {
        enc.memory_barrier();
    }
    rms_norm::dispatch_rms_norm(
        &mut enc,
        registry,
        device.metal_device(),
        hidden,
        &head.norm_w,
        &normed,
        &params,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm nextn hidden")?;
    enc.memory_barrier();

    let byte_offset = ((seq_len as u64 - 1) * hidden_size as u64) * 4;
    let last_normed = normed.slice_view(byte_offset, hidden_size as usize);
    let logits = apply_linear_projection_f32_with_ggml_type(
        &mut enc,
        registry,
        device,
        &last_normed,
        &head.lm_head,
        head.lm_head_ggml_type,
        1,
        hidden_size,
        vocab_size,
    )
    .context("lm_head projection from final nextn row")?;
    enc.commit_and_wait_labeled("output_head.nextn_norm_last_lm_head")
        .context("commit output_head nextn norm + last lm_head")?;

    Ok((
        download_f32(&logits).context("download nextn final logits")?,
        normed,
    ))
}

/// GPU output-head + top-K — return the top-K (index, value) pairs unsorted.
///
/// ADR-005 iter-25 Step 2.  Same RMSNorm + Q4 lm_head pipeline as
/// [`apply_output_head_gpu_into`], but instead of downloading the full
/// F32 logits vector (~600 KB / ~250 µs on Qwen3.6's 248K vocab), this
/// dispatches `mlx_native::ops::top_k::dispatch_top_k_f32` against the
/// post-commit logits buffer and returns only `top_k * 8` bytes
/// (`Vec<u32>` indices + `Vec<f32>` values).
///
/// The GPU top-K kernel collapses the dominant CPU-side
/// `select_nth_unstable_by` cost in `sampler_pure::sample_token` (the
/// O(V) partial-sort over 248K entries that bridges the 13 t/s gap
/// between greedy 130 t/s and sampling 117 t/s on the OLD dwq48 GGUF).
///
/// # Returns
///
/// A pair of `(top_indices, top_values)` `Vec`s of length exactly
/// `top_k`. Output order is NOT guaranteed (the kernel returns unsorted
/// pairs); callers that need sorted-descending order must sort
/// themselves on the K-element subset.
///
/// # Errors
///
/// In addition to all errors from [`apply_output_head_gpu_into_buf`]:
///   - `top_k == 0` or `top_k > 128` (kernel limit, see
///     `/opt/mlx-native/src/shaders/top_k.metal`'s `MAX_K`).
fn apply_output_head_gpu_into_topk(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
    top_k: u32,
) -> Result<(Vec<u32>, Vec<f32>)> {
    if top_k == 0 || top_k > 128 {
        return Err(anyhow!(
            "apply_output_head_gpu_into_topk: top_k={} must be in [1, 128]",
            top_k
        ));
    }

    // Stage A: encode RMSNorm + lm_head into an encoder (open, NOT
    // committed). This is the exact same pipeline as
    // `apply_output_head_gpu_into_buf`'s prefix; the split lets us
    // append the top_k_f32 dispatch in the SAME command buffer so the
    // whole output-head + top-K runs on one commit_and_wait. Cascading
    // two commit_and_waits would re-introduce the per-step CPU/GPU
    // round-trip (~50–100 µs each on Apple Silicon) the entire iter-25
    // optimization is supposed to skip.
    let (mut head_enc, _normed, logits_buf) = encode_output_head_into_encoder(
        caller_enc,
        device,
        registry,
        hidden,
        head,
        seq_len,
        hidden_size,
        vocab_size,
        eps,
        false,
    )?;

    // Stage B: allocate the top-K outputs and params buffer via the
    // decode pool. Direct `device.alloc_buffer` per step incurs a Metal
    // `newBuffer` syscall + `MTLResidencySet::addAllocation:` on every
    // decode step. The decode pool's bucket-rounding amortizes these
    // across all decode steps after the first (next call's
    // `pool.alloc_inner` finds a same-size, same-dtype buffer on the
    // free list and reuses it; ARC keeps it resident through the
    // eventual commit_and_wait via the pool's `in_use` list, and
    // `reset_decode_pool()` at the top of `forward_gpu_impl` cycles
    // them back to the free list each step).
    let out_indices = super::decode_pool::pooled_alloc_buffer(
        device,
        (top_k as usize) * 4,
        DType::U32,
        vec![top_k as usize],
    )
    .map_err(|e| anyhow!("alloc top_k out_indices: {e}"))?;
    let out_values = super::decode_pool::pooled_alloc_buffer(
        device,
        (top_k as usize) * 4,
        DType::F32,
        vec![top_k as usize],
    )
    .map_err(|e| anyhow!("alloc top_k out_values: {e}"))?;
    let mut params_buf =
        super::decode_pool::pooled_alloc_buffer(device, 8, DType::U32, vec![2usize])
            .map_err(|e| anyhow!("alloc top_k params: {e}"))?;
    {
        let s = params_buf
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow!("{e}"))?;
        s[0] = vocab_size;
        s[1] = top_k;
    }

    // Stage C: append top_k_f32 to the SAME encoder. RAW barrier:
    // top_k_f32 reads `logits_buf` written by lm_head two stages above.
    head_enc.enc.memory_barrier();
    mlx_native::ops::top_k::dispatch_top_k_f32(
        &mut head_enc.enc,
        registry,
        device.metal_device(),
        &logits_buf,
        &out_indices,
        &out_values,
        &params_buf,
        vocab_size,
        top_k,
    )
    .context("dispatch_top_k_f32")?;

    // Stage D: terminal commit_and_wait — drains output_head + top_k
    // AND, in the Phase-1 fusion, the caller's last-layer FFN dispatches.
    let label = if head_enc.is_carried_from_fused_caller() {
        "output_head.fused_norm_lm_head_topk_with_layer_ffn"
    } else {
        "output_head.fused_norm_lm_head_topk"
    };
    head_enc.commit_and_wait_labeled(label)?;

    // Stage E: read the K-element outputs out to host. ~K*8 bytes total.
    let top_indices = out_indices
        .as_slice::<u32>()
        .map_err(|e| anyhow!("read top_k out_indices: {e}"))?
        .to_vec();
    let top_values = out_values
        .as_slice::<f32>()
        .map_err(|e| anyhow!("read top_k out_values: {e}"))?
        .to_vec();
    Ok((top_indices, top_values))
}

/// Top-K equivalent of [`apply_output_head_gpu_last`] — returns the
/// top-K (index, value) pairs for the LAST prefill row's logits.
fn apply_output_head_gpu_last_topk(
    caller_enc: Option<mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
    eps: f32,
    top_k: u32,
) -> Result<(Vec<u32>, Vec<f32>)> {
    anyhow::ensure!(
        seq_len > 0,
        "apply_output_head_gpu_last_topk: empty sequence"
    );
    let byte_offset = ((seq_len as u64 - 1) * hidden_size as u64) * 4;
    let last_hidden = hidden.slice_view(byte_offset, hidden_size as usize);
    apply_output_head_gpu_into_topk(
        caller_enc,
        device,
        registry,
        &last_hidden,
        head,
        1,
        hidden_size,
        vocab_size,
        eps,
        top_k,
    )
}

/// Apply ONLY the final RMSNorm to the last token's hidden row, then download
/// the resulting F32 vector to CPU.
///
/// Wedge-3 / ADR-005 iter-216 Phase A.  This is the Qwen3.5/3.6 equivalent of
/// the chat-as-embedder helper Gemma exposes via
/// `MlxModelWeights::forward_embed_last` (`src/serve/forward_prefill.rs:1532`).
/// The semantics are identical: run the layer stack as a normal prefill, take
/// the last token's residual-stream hidden state, apply the model's final
/// `output_norm` (RMSNorm with eps=`cfg.rms_norm_eps`), and return the
/// F32 vector of length `hidden_size`.  L2 normalization is the caller's
/// responsibility — done in `Qwen35Model::forward_embed_last` so the GPU
/// path stays a pure RMSNorm dispatch with no extra kernel.
///
/// This deliberately reuses the existing `apply_output_head_gpu` RMSNorm
/// stage rather than introducing a new helper — the Gemma parity bar is
/// "RMSNormed last hidden state, F32, before lm_head" and that is exactly
/// what this slice produces.
fn apply_output_norm_only_last(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
) -> Result<Vec<f32>> {
    anyhow::ensure!(seq_len > 0, "apply_output_norm_only_last: empty sequence");
    let byte_offset = ((seq_len as u64 - 1) * hidden_size as u64) * 4;
    let last_hidden = hidden.slice_view(byte_offset, hidden_size as usize);

    // RMSNorm into a fresh `[1, hidden_size]` F32 buffer, then download.
    // The pooled allocator's lifetime hook keeps the transient anchored
    // under MLX_UNRETAINED_REFS=1 (matches the apply_output_head_gpu
    // pattern at forward_gpu.rs:450-483).
    let normed = super::decode_pool::pooled_alloc_buffer(
        device,
        hidden_size as usize * 4,
        DType::F32,
        vec![1usize, hidden_size as usize],
    )
    .map_err(|e| anyhow!("alloc embed_normed: {e}"))?;
    let mut params = super::decode_pool::pooled_alloc_buffer(device, 8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc embed norm params: {e}"))?;
    {
        let s = params.as_mut_slice::<f32>().map_err(|e| anyhow!("{e}"))?;
        s[0] = eps;
        s[1] = hidden_size as f32;
    }
    let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc embed output norm")?;
    rms_norm::dispatch_rms_norm(
        &mut enc,
        registry,
        device.metal_device(),
        &last_hidden,
        &head.norm_w,
        &normed,
        &params,
        1,
        hidden_size,
    )
    .context("dispatch_rms_norm embed output")?;
    enc.commit_and_wait().context("commit embed output norm")?;

    download_f32(&normed).context("download embed normed")
}

/// Single source of `&mut DecodeBuffers.logits_buf` from a `&DecodeBuffers`.
///
/// SAFETY: `decode_bufs` is borrowed via a `*mut DecodeBuffers` (see `forward_gpu_greedy`
/// at line ~1593) for the entire decode token; greedy-decode is single-threaded and
/// the same `bufs` reference is not aliased concurrently with this `&mut` borrow.
/// Only `logits_buf` is exposed mutably — no other field is touched.
///
/// This helper centralizes the pre-existing baseline interior-mutability cast so both
/// the single-CB output head (`apply_output_head_gpu_greedy_into`) and the legacy
/// 3-encoder fallback (`apply_output_head_gpu_greedy_legacy`) share ONE unsafe site
/// instead of duplicating the cast at every call site.
#[inline]
fn logits_buf_mut(bufs: &DecodeBuffers) -> &mut MlxBuffer {
    // SAFETY: see function-level doc.
    unsafe { &mut (*(bufs as *const DecodeBuffers as *mut DecodeBuffers)).logits_buf }
}

/// Decode-only greedy variant of `apply_output_head_gpu`.
///
/// Runs RMSNorm → lm_head GEMM → GPU argmax, then downloads 4 bytes
/// (one u32 token ID) instead of `vocab_size * 4` bytes (~600KB for
/// vocab_size=151936).  75× less data transferred per decode step.
///
/// Only correct for seq_len=1 greedy decoding (temperature=0).
/// Accepts pre-allocated `DecodeBuffers` to avoid per-call Metal allocation.
fn apply_output_head_gpu_greedy(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    hidden_size: u32,
    vocab_size: u32,
    _eps: f32,
    bufs: &DecodeBuffers,
) -> Result<u32> {
    // Use pre-allocated buffers from DecodeBuffers (zero Metal alloc overhead).
    let normed = &bufs.norm_out_buf;
    let norm_params = &bufs.norm_params_buf;
    let out_index = &bufs.argmax_index_buf;
    let out_value = &bufs.argmax_value_buf;
    let argmax_params = &bufs.argmax_params_buf;
    // logits_buf is &mut because apply_linear_projection_f32_into writes into it.
    // Centralized via `logits_buf_mut` (single unsafe site for the whole file).
    let logits_buf = logits_buf_mut(bufs);

    // ADR-015 P3 Stage 1 (S1): collapse the legacy 3-encoder output head
    // (norm + lm_head + argmax) into ONE encoder with two intra-CB
    // barriers between RAW dependencies.  Single terminal
    // `commit_and_wait_labeled` drains the GPU before the 4-byte
    // host read of `out_index` (the only fuse_safe=NO row in the P1
    // audit, which must remain a real wait).
    apply_output_head_gpu_greedy_into(
        None, // no caller-supplied encoder; we open + commit our own
        device,
        registry,
        hidden,
        head,
        hidden_size,
        vocab_size,
        normed,
        norm_params,
        &out_index,
        &out_value,
        argmax_params,
        logits_buf,
    )?;

    // ADR-015 iter61a-3: per-op bisection dumps for the output-head stage.
    // The terminal commit_and_wait above guarantees `normed` and `logits_buf`
    // contain finalized GPU writes, so as_slice reads are safe.
    if super::dump_bisect::is_enabled() {
        let step = super::dump_bisect::current_step().saturating_sub(1);
        super::dump_bisect::dump(
            step,
            None,
            "output_norm",
            normed,
            &[1, hidden_size as usize],
            device,
        );
        super::dump_bisect::dump(
            step,
            None,
            "argmax_logits",
            logits_buf,
            &[1, vocab_size as usize],
            device,
        );
    }

    // Download only 4 bytes (the winning token ID).
    let token_id = out_index
        .as_slice::<u32>()
        .map_err(|e| anyhow!("out_index as_slice: {e}"))?[0];
    Ok(token_id)
}

/// Caller-driven single-CB output head (norm + lm_head + argmax).
///
/// ADR-015 P3 Stage 1 (S1): when `caller_enc` is `Some`, the dispatches
/// are encoded into the caller's command buffer and NO commit is issued.
/// When `caller_enc` is `None`, this opens its own encoder and issues a
/// terminal `commit_and_wait_labeled("output_head.fused_norm_lm_argmax")`.
///
/// Either way, only ONE encoder is opened (vs the legacy 3-encoder path
/// at forward_gpu.rs:393-:417), with two intra-CB barriers:
///   - norm → barrier → lm_head (RAW: lm_head reads `normed`)
///   - lm_head → barrier → argmax (RAW: argmax reads `logits_buf`)
///
/// The terminal `commit_and_wait` is the only fuse_safe=NO row in the
/// P1 audit (host read of `out_index` 4-byte token id) and remains a
/// real wait per ADR-015 invariant.
#[allow(clippy::too_many_arguments)]
fn apply_output_head_gpu_greedy_into(
    caller_enc: Option<&mut mlx_native::CommandEncoder>,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    hidden_size: u32,
    vocab_size: u32,
    normed: &MlxBuffer,
    norm_params: &MlxBuffer,
    out_index: &MlxBuffer,
    out_value: &MlxBuffer,
    argmax_params: &MlxBuffer,
    logits_buf: &mut MlxBuffer,
) -> Result<()> {
    let seq_len = 1u32;

    // Helper: encode the 3-stage output head into a given encoder.
    fn encode_into(
        enc: &mut mlx_native::CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        hidden: &MlxBuffer,
        head: &OutputHeadGpu,
        hidden_size: u32,
        vocab_size: u32,
        seq_len: u32,
        normed: &MlxBuffer,
        norm_params: &MlxBuffer,
        out_index: &MlxBuffer,
        out_value: &MlxBuffer,
        argmax_params: &MlxBuffer,
        logits_buf: &mut MlxBuffer,
    ) -> Result<()> {
        // Stage 1: output_norm → normed.
        rms_norm::dispatch_rms_norm(
            enc,
            registry,
            device.metal_device(),
            hidden,
            &head.norm_w,
            normed,
            norm_params,
            seq_len,
            hidden_size,
        )
        .context("dispatch_rms_norm output greedy (single-CB)")?;
        // Barrier: lm_head reads `normed` written above.  Replaces the
        // legacy CB boundary at forward_gpu.rs:400→:404.
        enc.memory_barrier();

        // Stage 2: artifact-declared output head → logits_buf.
        apply_linear_projection_f32_into_with_ggml_type(
            enc,
            registry,
            device,
            normed,
            &head.lm_head,
            head.lm_head_ggml_type,
            logits_buf,
            seq_len,
            hidden_size,
            vocab_size,
        )
        .context("lm_head projection greedy (single-CB)")?;
        // Barrier: argmax reads `logits_buf` written above.  Replaces the
        // legacy CB boundary at forward_gpu.rs:410→:413.
        enc.memory_barrier();

        // Stage 3: argmax → out_index, out_value.
        dispatch_argmax_f32(
            enc,
            registry,
            device.metal_device(),
            logits_buf,
            out_index,
            out_value,
            argmax_params,
            vocab_size,
        )
        .context("dispatch_argmax_f32 greedy (single-CB)")?;
        Ok(())
    }

    if let Some(enc) = caller_enc {
        // Caller-driven path (S4 orchestrator): caller commits at the end.
        encode_into(
            enc,
            registry,
            device,
            hidden,
            head,
            hidden_size,
            vocab_size,
            seq_len,
            normed,
            norm_params,
            out_index,
            out_value,
            argmax_params,
            logits_buf,
        )
    } else {
        // Standalone path (legacy / non-S4): open + terminal wait.
        let mut enc = device
            .command_encoder().map(crate::inference::native_observation::encoder)
            .context("enc output_head.fused_norm_lm_argmax (greedy)")?;
        encode_into(
            &mut enc,
            registry,
            device,
            hidden,
            head,
            hidden_size,
            vocab_size,
            seq_len,
            normed,
            norm_params,
            out_index,
            out_value,
            argmax_params,
            logits_buf,
        )?;
        // Terminal commit_and_wait: the only fuse_safe=NO row in the P1
        // audit — host read of out_index follows immediately.
        enc.commit_and_wait_labeled("output_head.fused_norm_lm_argmax")
            .context("commit output_head.fused_norm_lm_argmax greedy")?;
        Ok(())
    }
}

/// Legacy 3-encoder output head — pixel-identical to HEAD-pre-Stage-1.
///
/// Activated by `HF2Q_LEGACY_PER_LAYER_CB=1` for the 7-day soak window.
/// Same code path as the pre-Stage-1 `apply_output_head_gpu_greedy` body:
/// 3 separate encoders (output_norm + lm_head + argmax), with the argmax
/// encoder doing the only `commit_and_wait_labeled`.
fn apply_output_head_gpu_greedy_legacy(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    hidden: &MlxBuffer,
    head: &OutputHeadGpu,
    hidden_size: u32,
    vocab_size: u32,
    _eps: f32,
    bufs: &DecodeBuffers,
) -> Result<u32> {
    let seq_len = 1u32;

    let normed = &bufs.norm_out_buf;
    let norm_params = &bufs.norm_params_buf;
    let out_index = &bufs.argmax_index_buf;
    let out_value = &bufs.argmax_value_buf;
    let argmax_params = &bufs.argmax_params_buf;
    // Centralized via `logits_buf_mut` (single unsafe site for the whole file).
    let logits_buf = logits_buf_mut(bufs);

    let mut enc_norm = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc output_norm legacy")?;
    rms_norm::dispatch_rms_norm(
        &mut enc_norm,
        registry,
        device.metal_device(),
        hidden,
        &head.norm_w,
        &normed,
        &norm_params,
        seq_len,
        hidden_size,
    )
    .context("dispatch_rms_norm output legacy")?;
    enc_norm.commit_labeled("output_head.norm");
    drop(enc_norm);

    let mut enc_lm = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc lm_head legacy")?;
    apply_linear_projection_f32_into_with_ggml_type(
        &mut enc_lm,
        registry,
        device,
        &normed,
        &head.lm_head,
        head.lm_head_ggml_type,
        logits_buf,
        seq_len,
        hidden_size,
        vocab_size,
    )
    .context("lm_head projection legacy")?;
    enc_lm.commit_labeled("output_head.lm_head_native");
    drop(enc_lm);

    let mut enc_argmax = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc argmax legacy")?;
    dispatch_argmax_f32(
        &mut enc_argmax,
        registry,
        device.metal_device(),
        &logits_buf,
        &out_index,
        &out_value,
        &argmax_params,
        vocab_size,
    )
    .context("dispatch_argmax_f32 legacy")?;
    enc_argmax
        .commit_and_wait_labeled("output_head.argmax")
        .context("commit argmax legacy")?;

    let token_id = out_index
        .as_slice::<u32>()
        .map_err(|e| anyhow!("out_index as_slice: {e}"))?[0];
    Ok(token_id)
}

// ================================================================
// Residual add (GPU → CPU → GPU, fast for small hidden dims)
// ================================================================

/// Residual add on the GPU: returns a new buffer containing `dst + src`.
///
/// Uses the `elementwise_add_f32` Metal kernel — no CPU round-trip.
/// This replaces the previous download→add→upload pattern and eliminates
/// 2 GPU syncs per residual connection (2 per layer × 40 layers = 80 per token).
fn residual_add_gpu(
    dst: &MlxBuffer,
    src: &MlxBuffer,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
) -> Result<MlxBuffer> {
    // Historical pooled-output wrapper: every pre-#296 call site consumes
    // the result within the current decode token / layer (the pool resets
    // at the top of the next token, never between layers), so a pooled
    // output is safe there. The prefill writer-site arm below is the one
    // caller whose result becomes the cross-layer residual stream — it
    // must use the device-allocated core (see
    // `residual_add_gpu_with_out_alloc`).
    residual_add_gpu_with_out_alloc(dst, src, device, registry, true)
}

/// ADR-053 dual hook sites (#296 fix): [`residual_add_gpu`] core with an
/// out-allocation switch. `pooled_out=true` keeps the historical pooled
/// output (decode discipline — the pool resets at the top of the next
/// token, never between layers). `pooled_out=false` device-allocates the
/// output: REQUIRED at prefill whenever the add's result becomes the
/// cross-layer residual stream (`hidden`), because
/// `reset_for_prefill_chunk` (the per-K-boundary pool reset at each layer
/// bottom in `forward_gpu_impl`) recycles every pooled buffer back to the
/// free list while the stream is still live — the next layer's pooled
/// scratches then re-issue the same Metal storage over it (the W-5b.15 /
/// iter40 pool-recycling failure mode: garbage residual stream within 1-2
/// layers, gibberish tokens; the #296 dose-0 writer-site garbage).
fn residual_add_gpu_with_out_alloc(
    dst: &MlxBuffer,
    src: &MlxBuffer,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    pooled_out: bool,
) -> Result<MlxBuffer> {
    let n = dst.element_count();
    anyhow::ensure!(
        n == src.element_count(),
        "residual_add_gpu: length mismatch dst={} src={}",
        n,
        src.element_count()
    );
    // ADR-015 iter14: scratch-lift — `residual_add_gpu` is a helper that
    // allocates `out`, dispatches into it, commits inline (`commit_and_wait`
    // below), then returns `out`.  The function-level local holds ARC
    // through the commit, so this is safe under unretained refs already;
    // the lift normalizes the lifecycle and removes any need for callers
    // to reason about it.
    let out = if pooled_out {
        super::decode_pool::pooled_alloc_buffer(device, n * 4, DType::F32, vec![n])
            .map_err(|e| anyhow!("residual_add_gpu alloc: {e}"))?
    } else {
        device
            .alloc_buffer(n * 4, DType::F32, vec![n])
            .map_err(|e| anyhow!("residual_add_gpu device alloc: {e}"))?
    };
    let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).context("enc residual_add")?;
    elementwise_add(
        &mut enc,
        registry,
        device.metal_device(),
        dst,
        src,
        &out,
        n,
        DType::F32,
    )
    .map_err(|e| anyhow!("elementwise_add: {e}"))?;
    enc.commit_and_wait().context("commit residual_add")?;
    Ok(out)
}

// ================================================================
// Qwen35Model::forward_gpu
// ================================================================

impl Qwen35Model {
    /// Resolve the output-head representation used by GPU inference.
    ///
    /// GGUF-backed models always retain the exact conversion-time encoded
    /// tensor and its recorded GGML type. Synthetic/lazy models and explicit
    /// replacement weights remain F32: inference does not make a second
    /// quantization decision after conversion.
    fn materialize_output_head_weight(&self, device: &MlxDevice) -> Result<(MlxBuffer, GgmlType)> {
        if let Some((native, source)) = self.resolved_native_output_head()? {
            ensure!(
                native.info.rows == self.cfg.vocab_size as usize
                    && native.info.cols == self.cfg.hidden_size as usize,
                "native output head {source} shape [{}, {}] != [{}, {}]",
                native.info.rows,
                native.info.cols,
                self.cfg.vocab_size,
                self.cfg.hidden_size,
            );
            tracing::info!(
                source,
                ggml_type = ?native.info.ggml_dtype,
                "qwen35 output head: using conversion-time GGUF representation"
            );
            return Ok((native.buffer.clone(), native.info.ggml_dtype));
        }

        ensure!(
            self.output_weight.len()
                == self.cfg.vocab_size as usize * self.cfg.hidden_size as usize,
            "F32 output.weight length {} != {}",
            self.output_weight.len(),
            self.cfg.vocab_size as usize * self.cfg.hidden_size as usize,
        );
        tracing::info!(
            ggml_type = ?GgmlType::F32,
            "qwen35 output head: using exact F32 synthetic/replacement representation"
        );
        Ok((
            upload_f32_weight(&self.output_weight, device)
                .context("materialize exact F32 synthetic/replacement output head")?,
            GgmlType::F32,
        ))
    }

    /// End-to-end GPU forward pass (prefill or single-token decode, stateful).
    ///
    /// # Arguments
    ///
    /// - `tokens`: input token IDs, length = seq_len.  For decode this is
    ///   `[1]`; for prefill it is the full prompt token vector.
    /// - `positions_flat`: per-token axis positions in flat `[4 * seq_len]`
    ///   i32 layout expected by the IMROPE kernel:
    ///   `positions_flat[axis * seq_len + t]` = axis-a coordinate for token t.
    ///   For text-only Qwen3.5, replicate the absolute position index across
    ///   all 4 axes.
    /// - `kv_cache`: hybrid KV cache carrying DeltaNet SSM state (conv +
    ///   recurrent) per linear-attention layer.  State is **read before** and
    ///   **written back after** each `build_delta_net_layer` call so that
    ///   decode steps correctly propagate SSM context.  Full-attention layers
    ///   do not yet use the cache K/V slots (KV-append for full-attn is a
    ///   follow-up once the full-attn SDPA kernel gains an incremental path).
    ///
    /// # Returns
    ///
    /// `[seq_len * vocab_size]` logits, row-major.  For decode the caller
    /// takes the last (and only) row.
    ///
    /// # Errors
    ///
    /// Returns an error if tokens is empty, if positions length doesn't match
    /// `4 * seq_len`, or if any GPU op fails.
    pub fn forward_gpu(
        &self,
        tokens: &[u32],
        positions_flat: &[i32], // [4 * seq_len] axis-major
        kv_cache: &mut HybridKvCache,
        // ADR-040 Phase B4a (2026-05-23): which physical slot this forward
        // pass writes into. `SlotId(0)` preserves pre-ADR-040 single-seq
        // behaviour byte-for-byte (the canonical reference for the H2
        // byte-equivalence pin). `SlotId(N)` with `N < kv_cache.n_seqs`
        // routes the per-layer cursor reads/writes to that slot's
        // `current_len[N]` entry; the GPU-side KV-buffer rebasing
        // (`slot.k`/`slot.v` byte offset = `N * n_kv_heads * max_seq_len *
        // head_dim * 4`) is implemented at B4a-cont (commit 1d3b13ef)
        // for F32 full-attn paths via `MlxBuffer::slice_view` on the
        // per-slot region. TQ packed/norm buffers use the same zero-copy
        // outer-sequence slot views, so F32 and TQ both address SlotId(N)
        // without copying or rebasing the owning allocation. Bounds checked at the
        // public entry — out-of-range `slot_id` returns an error naming
        // the slot + `kv_cache.n_seqs` per ADR-040 §7 fail-loud mantra.
        slot_id: SlotId,
    ) -> Result<Vec<f32>> {
        self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::All,
            &[],
            None,
            None,
            None,
            None,
            slot_id,
            None,
        )
    }

    /// Forward pass that returns only the final token's logits.
    ///
    /// This preserves the generation/coherence surface for prefill sampling
    /// while avoiding materialization of `[seq_len, vocab]` logits.  Use this
    /// when callers only need the next-token distribution.
    ///
    /// # `slot_id` contract (ADR-040 Phase B4b, 2026-05-24)
    ///
    /// `SlotId(0)` reads/writes `current_len[0]` and is byte-identical to
    /// the pre-ADR-040 single-seq path (pinned by H17).  `SlotId(N>0)` with
    /// `N < kv_cache.n_seqs` routes per-layer cursor reads/writes AND
    /// GPU-side K/V byte offsets to slot `N`'s region via the F32 full-attn
    /// slot-offset wiring shipped in B4a-cont (§6.1.5).  Bounds-checked at
    /// the public entry of `forward_gpu_impl`.
    ///
    /// TQ-active multi-slot uses zero-copy views over the packed and norms
    /// buffers' outer sequence axis. The same slot identity therefore reaches
    /// cursor state, F32 KV, and TQ KV.
    pub fn forward_gpu_last_logits(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<Vec<f32>> {
        self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::Last,
            &[],
            None,
            None,
            None,
            None,
            slot_id,
            None,
        )
    }

    /// Final-token logits plus every post-output-RMSNorm verifier row.
    ///
    /// The hidden buffer is Qwen's `h_nextn` input for MTP. Its shape is
    /// `[tokens.len(), hidden_size]`; unlike `forward_gpu_with_hidden`, it is
    /// normalized by the target output norm. Only the final row is projected
    /// to logits, so prefill does not materialize `[seq_len, vocab]`.
    pub fn forward_gpu_last_logits_with_hidden(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<(Vec<f32>, MlxBuffer)> {
        let mut nextn_hidden_out = None;
        let logits = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::Last,
            &[],
            None,
            None,
            Some(&mut nextn_hidden_out),
            None,
            slot_id,
            None,
        )?;
        let hidden = nextn_hidden_out.ok_or_else(|| {
            anyhow!("forward_gpu_last_logits_with_hidden: nextn hidden buffer was not captured")
        })?;
        Ok((logits, hidden))
    }

    /// Top-K variant of [`Self::forward_gpu_last_logits`].
    ///
    /// ADR-005 iter-25 — GPU top-K sampling. Same forward pass as
    /// `forward_gpu_last_logits` (final RMSNorm + Q4 lm_head matmul), but
    /// the output-head step replaces the host download of all
    /// `vocab_size` F32 logits (~600 KB / ~250 µs on Qwen3.6's 248K
    /// vocab) with an in-GPU `top_k_f32` dispatch, returning only the
    /// top-K (index, value) pairs (~K * 8 bytes).
    ///
    /// Used by the sampling decode loop in [`crate::serve::sampler_pure`]
    /// when the caller's sampling chain is "simple" enough that only the
    /// top-K logits are needed (no repetition penalty, top_k explicitly
    /// in `[1, 128]`, temperature > 0). Skips the ~700 µs/step CPU
    /// `select_nth_unstable_by` partial-sort over the full vocab —
    /// closes the 13 t/s gap between sampling 117 t/s and greedy
    /// 130 t/s on qwen3.6-35B-A3B-dwq48.
    ///
    /// # Returns
    ///
    /// `(top_indices, top_values)`: two parallel `Vec`s of length
    /// exactly `top_k`. Output order is NOT guaranteed (kernel returns
    /// unsorted); the sampling caller sorts on the K-element subset.
    ///
    /// # Errors
    ///
    /// In addition to all errors from `forward_gpu_last_logits`:
    ///   * `top_k == 0` or `top_k > 128` (kernel `MAX_K`).
    ///
    /// # `slot_id` contract
    ///
    /// Same as [`Self::forward_gpu_last_logits`] (ADR-040 Phase B4b).
    pub fn forward_gpu_last_topk(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        top_k: u32,
        slot_id: SlotId,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if top_k == 0 || top_k > 128 {
            return Err(anyhow!(
                "forward_gpu_last_topk: top_k={} must be in [1, 128]",
                top_k
            ));
        }
        let mut topk_slot: Option<(Vec<u32>, Vec<f32>)> = None;
        let _empty = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::TopK { k: top_k },
            &[],
            None,
            Some(&mut topk_slot),
            None,
            None,
            slot_id,
            None,
        )?;
        topk_slot.ok_or_else(|| {
            anyhow!(
                "forward_gpu_last_topk: top-K out-parameter not populated by \
                 forward_gpu_impl (internal invariant violation)"
            )
        })
    }

    /// Soft-token-aware variant of [`Self::forward_gpu_last_logits`].
    ///
    /// ADR-005 Phase 4 Wedge-4a (2026-05-01).  Closes the last
    /// `qwen35_not_implemented_err()` arm in
    /// `crate::serve::api::engine::worker_run`.  Identical semantics to
    /// `forward_gpu_last_logits` except: for any prompt position `p`
    /// that lies within a [`SoftTokenInjection`] range, the standard
    /// embedding-table lookup at the embed step is REPLACED by the
    /// corresponding row of the supplied override `MlxBuffer`.  Every
    /// other op (per-layer attn / FFN / output norm / lm_head) is
    /// byte-identical to the text-only path.
    ///
    /// The mRoPE 4-axis position layout already supports the vision
    /// shape — callers populate `positions_flat[4*p..4*p+4] = [t, h, w, 0]`
    /// for image-patch positions and `[t, t, t, t]` for text positions.
    /// No new mRoPE kernel work; the existing
    /// `imrope_inplace`/`apply_imrope` kernel at
    /// `mlx-native/src/ops/rope_multi.rs` consumes the per-axis
    /// positions as-is.  See ADR-005 Phase 4 Wedge-4 plan for the full
    /// vision integration sequence (Wedge-4a opens the API; Wedge-4b
    /// adds the qwen3vl ViT + qwen3vl_merger projector + DeepStack
    /// taps).
    ///
    /// **Wedge-4a scope.** This entry point lands the soft-token
    /// PLUMBING only: a real forward run with override-aware embeddings
    /// and the existing 4-axis mRoPE.  No vision encoder / mmproj /
    /// patch merger.  An empty `soft_tokens` slice is byte-identical to
    /// `forward_gpu_last_logits`.
    ///
    /// # Errors
    ///
    /// In addition to the base `forward_gpu_last_logits` error set:
    ///   * Any `SoftTokenInjection.range` extends past `tokens.len()`.
    ///   * Two `SoftTokenInjection` ranges overlap.
    ///   * `embeddings.byte_len()` is too small for
    ///     `range.len() × hidden_size × 4`.
    ///
    /// # `slot_id` contract
    ///
    /// Same as [`Self::forward_gpu_last_logits`] (ADR-040 Phase B4b).
    pub fn forward_gpu_last_logits_with_soft_tokens(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        soft_tokens: &[crate::serve::forward_prefill::SoftTokenInjection<'_>],
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<Vec<f32>> {
        self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::Last,
            soft_tokens,
            None,
            None,
            None,
            None,
            slot_id,
            None,
        )
    }

    /// Soft-token + DeepStack-aware forward (ADR-005 iter-224 Wedge-4c.5).
    ///
    /// Identical to [`forward_gpu_last_logits_with_soft_tokens`] when
    /// `deepstack` is `None`. When `Some`, additionally:
    ///
    ///   1. After the standard embed step, no extra change at layer 0's
    ///      input — the base-chunk substitution must already live inside
    ///      `soft_tokens[i].embeddings` (the caller is responsible for
    ///      installing the BASE chunk there; chunks 1..n_deepstack go
    ///      into `deepstack.chunks`).
    ///   2. After the post-FFN-residual at LM layer `il` for `il < n_deepstack`,
    ///      dispatches `image_token_residual_add_gpu` to add chunk `il`
    ///      at the image-token positions.
    ///
    /// **Caller contract for the augmented-embed split**:
    ///
    ///   * `soft_tokens[i].embeddings` carries the **base** chunk row
    ///     for each image token (i.e. the first `hidden` floats of each
    ///     augmented row). The `embed_tokens_gpu_with_soft_tokens` path
    ///     consumes this verbatim.
    ///   * `deepstack.chunks[j]` carries chunk `(j+1)` of the augmented
    ///     embed (the deepstack chunk for ViT-flagged-layer index `j`).
    ///     Length j+1 starts at the second slot — matches qwen3vl.cpp:97's
    ///     `(il + 1) * n_embd * sizeof(float)` byte offset.
    ///
    /// Producing these from the augmented `[n_image_tokens, lm_hidden *
    /// (1 + N_deepstack)]` buffer at the engine seam is Wedge-4d's
    /// responsibility; this entry point is the LM-side bottom-half.
    ///
    /// # Errors
    ///
    /// In addition to the base error set:
    ///   * `deepstack.image_token_positions[k] >= tokens.len()`.
    ///   * `deepstack.chunks[i].byte_len()` insufficient for
    ///     `n_image_tokens * hidden * 4` (per-chunk shape mismatch).
    ///   * `deepstack.n_deepstack() > num_hidden_layers` (out-of-range
    ///     LM layer requested).
    ///
    /// # `slot_id` contract
    ///
    /// Same as [`Self::forward_gpu_last_logits`] (ADR-040 Phase B4b).
    /// The deepstack vision augmentation path is per-slot like the rest
    /// of the decode path — the deepstack residual-add and soft-token
    /// override happen on caller-owned `MlxBuffer`s and do NOT touch the
    /// per-slot K/V region, so they inherit `slot_id` from the wrapping
    /// `forward_gpu_impl` call without additional kernel work.
    pub fn forward_gpu_last_logits_with_soft_tokens_and_deepstack(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        soft_tokens: &[crate::serve::forward_prefill::SoftTokenInjection<'_>],
        deepstack: Option<&crate::serve::forward_prefill::DeepstackInjection<'_>>,
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<Vec<f32>> {
        self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::Last,
            soft_tokens,
            deepstack,
            None,
            None,
            None,
            slot_id,
            None,
        )
    }

    /// Chat-as-embedder forward pass — return the L2-normalized last-token
    /// hidden state instead of logits.
    ///
    /// Wedge-3 / ADR-005 iter-216 Phase A.  Mirrors Gemma's
    /// `MlxModelWeights::forward_embed_last` (`src/serve/forward_prefill.rs:1532`)
    /// for the Qwen3.5/3.6 SERVE-side `/v1/embeddings` path. The returned
    /// vector has length `cfg.hidden_size` (e.g. 5120 for Qwen3.6 27B).
    ///
    /// Pipeline:
    ///   1. Run the standard layer stack (`forward_gpu_impl`) over the
    ///      prompt tokens with `OutputHeadMode::EmbedLast`.  The internal
    ///      output-head path skips the `lm_head` matmul and instead applies
    ///      only the final RMSNorm to the last token's residual stream
    ///      (`apply_output_norm_only_last`).
    ///   2. L2-normalize the resulting vector on CPU so callers can compute
    ///      cosine similarity by dot product.  1e-12 floor matches the
    ///      Gemma + BERT lane normalization (`bert_l2_normalize_gpu` epsilon).
    ///
    /// # Errors
    ///
    /// Same error surface as `forward_gpu`: empty tokens, positions length
    /// mismatch, GPU op failures.  Plus an internal `ensure!` if the
    /// downloaded F32 vector is shorter than `hidden_size` (impossible in
    /// correct operation; defensive assertion).
    ///
    /// # `slot_id` contract
    ///
    /// Same as [`Self::forward_gpu_last_logits`] (ADR-040 Phase B4b).
    /// The embed-last path is functionally single-stream today (chat-as-
    /// embedder, no concurrent batching) — but the signature accepts a
    /// `slot_id` to be uniform with the rest of the decode-side surface
    /// and to keep the public API homogeneous for future slot-aware
    /// embedding workloads.
    pub fn forward_embed_last(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(anyhow!("forward_embed_last: empty tokens"));
        }
        let mut out = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::EmbedLast,
            &[],
            None,
            None,
            None,
            None,
            slot_id,
            None,
        )?;
        let h = self.cfg.hidden_size as usize;
        anyhow::ensure!(
            out.len() >= h,
            "forward_embed_last: returned {} f32 elements, expected at least {}",
            out.len(),
            h,
        );
        out.truncate(h);

        // L2 normalize so consumers can compute cosine similarity by dot
        // product.  Same convention as Gemma's forward_embed_last and the
        // bert_l2_normalize_gpu epsilon.
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        let denom = if norm < 1e-12 { 1e-12 } else { norm };
        for v in out.iter_mut() {
            *v /= denom;
        }
        Ok(out)
    }

    /// Forward pass that also returns the final residual-stream hidden buffer
    /// before output RMSNorm. Used by MTP speculative decoding so the draft
    /// block can consume verifier hidden state without a CPU readback.
    pub fn forward_gpu_with_hidden(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        // ADR-040 Phase B4a (2026-05-23): see `forward_gpu` for the
        // `slot_id` contract — `SlotId(0)` is byte-identical to the
        // pre-ADR-040 single-seq path; `SlotId(N>0)` rebases the
        // per-layer cursor reads/writes. Bounds-checked at the public
        // entry of `forward_gpu_impl`.
        slot_id: SlotId,
    ) -> Result<(Vec<f32>, MlxBuffer)> {
        let mut hidden_out = None;
        let logits = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            Some(&mut hidden_out),
            OutputHeadMode::All,
            &[],
            None,
            None,
            None,
            None,
            slot_id,
            None,
        )?;
        let hidden = hidden_out
            .ok_or_else(|| anyhow!("forward_gpu_with_hidden: hidden buffer was not captured"))?;
        Ok((logits, hidden))
    }

    /// Full per-position logits plus post-output-RMSNorm `h_nextn` rows.
    ///
    /// Speculative verification uses the returned row `accepted` as the next
    /// pending target hidden state. The legacy `forward_gpu_with_hidden`
    /// remains pre-norm for activation/DFlash callers.
    pub fn forward_gpu_with_nextn_hidden(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<(Vec<f32>, MlxBuffer)> {
        let mut nextn_hidden_out = None;
        let logits = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::All,
            &[],
            None,
            None,
            Some(&mut nextn_hidden_out),
            None,
            slot_id,
            None,
        )?;
        let hidden = nextn_hidden_out.ok_or_else(|| {
            anyhow!("forward_gpu_with_nextn_hidden: nextn hidden buffer was not captured")
        })?;
        Ok((logits, hidden))
    }

    /// Full per-position logits retained in unified GPU memory plus the
    /// post-output-RMSNorm `h_nextn` rows used by speculative verification.
    ///
    /// The output-head command buffer is still completed before this method
    /// returns, so callers may inspect or mutate the returned logits through
    /// `MlxBuffer::as_mut_slice` without an additional synchronization. This
    /// avoids the verifier-only `[rows, vocab]` `Vec<f32>` allocation and
    /// copy while preserving the canonical CPU sampler over the same F32
    /// values.
    pub fn forward_gpu_with_nextn_hidden_buffer(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        slot_id: SlotId,
    ) -> Result<(MlxBuffer, MlxBuffer)> {
        let mut nextn_hidden_out = None;
        let mut logits_buffer_out = None;
        let downloaded = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::All,
            &[],
            None,
            None,
            Some(&mut nextn_hidden_out),
            Some(&mut logits_buffer_out),
            slot_id,
            None,
        )?;
        debug_assert!(
            downloaded.is_empty(),
            "buffer-returning verifier path must not download logits"
        );
        let logits = logits_buffer_out.ok_or_else(|| {
            anyhow!("forward_gpu_with_nextn_hidden_buffer: logits buffer was not captured")
        })?;
        let hidden = nextn_hidden_out.ok_or_else(|| {
            anyhow!("forward_gpu_with_nextn_hidden_buffer: nextn hidden buffer was not captured")
        })?;
        Ok((logits, hidden))
    }

    /// DFlash-aware selected-output capture. Each selected layer writes its
    /// waited F32 residual directly into the session-owned final backing.
    /// Diagnostic `LayerActivations` capture remains a separate explicit mode;
    /// DFlash retains neither diagnostic input nor output slabs.
    ///
    /// When `dflash_capture` is `None`, behavior is byte-identical to
    /// [`Self::forward_gpu_with_hidden`].
    fn forward_gpu_with_hidden_dflash_mode(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        dflash_capture: Option<
            &mut crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession,
        >,
        // ADR-040 Phase B4d (2026-05-30, this iter): dflash variant
        // now accepts `slot_id` (was hard-coded SlotId(0) per B4a /
        // B4d deferral).  `SlotId(0)` is byte-identical to pre-B4d
        // (delegates to `forward_gpu_with_hidden` / `forward_gpu_impl`
        // at slot 0); `SlotId(N>0)` rebases through the B4a-cont
        // slice_view discipline.  Bounds-checked at `forward_gpu_impl`
        // entry per B4a's `slot_id.0 < n_seqs` contract.
        slot_id: SlotId,
        output_mode: OutputHeadMode,
    ) -> Result<(Vec<f32>, MlxBuffer)> {
        let Some(session) = dflash_capture else {
            return match output_mode {
                OutputHeadMode::All => {
                    self.forward_gpu_with_hidden(tokens, positions_flat, kv_cache, slot_id)
                }
                OutputHeadMode::Last => self.forward_gpu_last_logits_with_hidden(
                    tokens,
                    positions_flat,
                    kv_cache,
                    slot_id,
                ),
                _ => unreachable!("DFlash capture supports All or Last output heads"),
            };
        };
        // Validate session layout matches this forward call before
        // running the (expensive) forward — fail fast.
        let seq_len = tokens.len();
        let hs = self.cfg.hidden_size as usize;
        if session.seq_len != seq_len {
            return Err(anyhow!(
                "forward_gpu_with_hidden_dflash: session.seq_len={} != tokens.len()={}",
                session.seq_len,
                seq_len,
            ));
        }
        if session.hidden_size != hs {
            return Err(anyhow!(
                "forward_gpu_with_hidden_dflash: session.hidden_size={} != cfg.hidden_size={}",
                session.hidden_size,
                hs,
            ));
        }
        let n_layers = self.layers.len();
        for &layer_idx in &session.target_layer_ids {
            if layer_idx >= n_layers {
                return Err(anyhow!(
                    "forward_gpu_with_hidden_dflash: target_layer_ids[i]={} >= n_layers={}",
                    layer_idx,
                    n_layers,
                ));
            }
        }
        session.as_view().validate(seq_len, hs)
            .context("forward_gpu_with_hidden_dflash: capture layout")?;
        let mut hidden_out = None;
        let logits = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            Some(ForwardCapture::DFlash(session)),
            Some(&mut hidden_out),
            output_mode,
            &[],
            None,
            None,
            None,
            None,
            // ADR-040 Phase B4d (2026-05-30): dflash variant now
            // routes `slot_id` verbatim through the capture path
            // (was hard-coded SlotId(0) per B4a deferral).
            slot_id,
            None,
        )?;
        let hidden = hidden_out.ok_or_else(|| {
            anyhow!("forward_gpu_with_hidden_dflash: hidden buffer was not captured")
        })?;
        Ok((logits, hidden))
    }

    /// Target forward with selected layer captures and only the last logits row.
    pub fn forward_gpu_last_logits_with_hidden_dflash(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        dflash_capture: Option<
            &mut crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession,
        >,
        slot_id: SlotId,
    ) -> Result<(Vec<f32>, MlxBuffer)> {
        self.forward_gpu_with_hidden_dflash_mode(
            tokens,
            positions_flat,
            kv_cache,
            dflash_capture,
            slot_id,
            OutputHeadMode::Last,
        )
    }

    /// Target forward with selected layer captures and every logits row.
    pub fn forward_gpu_with_hidden_dflash(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        dflash_capture: Option<
            &mut crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession,
        >,
        slot_id: SlotId,
    ) -> Result<(Vec<f32>, MlxBuffer)> {
        self.forward_gpu_with_hidden_dflash_mode(
            tokens,
            positions_flat,
            kv_cache,
            dflash_capture,
            slot_id,
            OutputHeadMode::All,
        )
    }

    /// Steer one layer in the encoder that computed it, when a GLP vector is
    /// bound. `output` is the layer's FFN result in place. `residual` is given
    /// when it is not in `output` yet. A vector for the post-layer residual
    /// edits the sum; one for the FFN output edits before the sum. Later
    /// readers in the same encoder need a memory barrier.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn steer_layer(
        &self,
        enc: &mut mlx_native::CommandEncoder,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        layer: usize,
        output: &MlxBuffer,
        residual: Option<&MlxBuffer>,
        rows: u32,
        hidden: u32,
    ) -> Result<()> {
        let Some(glp) = self.glp.as_ref() else {
            return Ok(());
        };
        let add = |enc: &mut mlx_native::CommandEncoder, registry: &mut KernelRegistry| {
            let Some(residual) = residual else {
                return Ok(());
            };
            enc.memory_barrier();
            let n = rows as usize * hidden as usize;
            elementwise_add(
                enc, registry, device.metal_device(), output, residual, output, n, DType::F32,
            )
            .map_err(|e| anyhow!("GLP residual add layer {layer}: {e}"))
        };
        let writer = glp.steers_ffn_output();
        if !writer {
            add(enc, registry)?;
        }
        if let Some(direction) = glp.direction_for(layer as u32) {
            enc.memory_barrier();
            crate::inference::glp::encode_layer_gpu(
                enc, device, registry, output, direction, glp.mode(), glp.alpha, rows, hidden,
            )
            .with_context(|| format!("GLP layer {layer}"))?;
        }
        if writer {
            add(enc, registry)?;
        }
        Ok(())
    }

    /// The forward routes of this model and process that have no folded
    /// form ([`super::prefill_fold::UnfoldedRoutes`]).
    pub(crate) fn unfolded_routes(&self) -> super::prefill_fold::UnfoldedRoutes {
        super::prefill_fold::UnfoldedRoutes {
            dump_bisect: super::dump_bisect::is_enabled(),
            dense_q_split_profile: super::execution_dispatch::dense_q_split_profile_enabled(),
            moe_route_override: super::prefill_fold::moe_route_override(),
            scratch_reset_off: !layer_scratch_resets(),
        }
    }

    /// Whether the cue fold ([`super::prefill_fold`]) is exact for this
    /// model in the open prefill scope: no route without a folded form is
    /// active, and every product a folded forward runs once over both
    /// segments takes the prepared row-tile MM, whose output row depends on
    /// that input row alone. Full attention is built per segment and needs
    /// no such guarantee. A quantized MoE FFN runs once over all rows of the
    /// forward's segments of more than 32 rows
    /// ([`super::prefill_joint::MOE_ROW_EXACT_MIN_ROWS`]), which is exact
    /// only while mlx-native changes kernel family at that row count: with
    /// `HF2Q_MM_ID_ROUTING_THRESHOLD` set, a MoE model keeps one forward
    /// per segment and per slot. An F32 FFN has no prepared kernel.
    pub(crate) fn prefill_fold_exact(&self) -> Result<bool> {
        self.prefill_fold_exact_under(self.unfolded_routes())
    }

    /// [`Self::prefill_fold_exact`] for the given route state.
    pub(crate) fn prefill_fold_exact_under(
        &self,
        routes: super::prefill_fold::UnfoldedRoutes,
    ) -> Result<bool> {
        if routes.any() {
            return Ok(false);
        }
        self.ensure_gpu_cache_primed()?;
        GPU_CACHE.with(|cell| -> Result<bool> {
            let guard = cell.borrow();
            let cache = guard
                .as_ref()
                .ok_or_else(|| anyhow!("prefill_fold_exact: GPU_CACHE not initialized"))?;
            ensure!(
                gpu_cache_matches_model(cache, self),
                "prefill_fold_exact: GPU_CACHE belongs to a different Qwen35Model"
            );
            Ok(prefill_layers_prepared(&cache.layer_weights, &self.cfg, routes))
        })
    }

    /// One prompt-prefill forward over the last content chunk and the
    /// generation cue behind it ([`super::prefill_fold`]). `prefix_rows`
    /// content rows end at the stable prompt boundary, whose physical cursor
    /// is `boundary_len`; `image` is the checkpoint storage the caller
    /// allocated ([`HybridKvCache::boundary_anchor_image`]) before it chose
    /// the fold. Returns the last-row logits, the logits of the last content
    /// row, and the slot checkpoint at the boundary: what a forward over the
    /// content rows, [`HybridKvCache::snapshot_slot_anchor`], and a forward
    /// over the cue rows produce, bit for bit. The caller opens the prefill
    /// scope and has checked [`Self::prefill_fold_exact`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpu_last_logits_folded(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        dflash_capture: Option<
            &mut crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession,
        >,
        slot_id: SlotId,
        prefix_rows: usize,
        boundary_len: usize,
        image: super::kv_cache::LaAnchorImage,
    ) -> Result<FoldedPrefill> {
        ensure!(
            super::prefill_fold::rows_admitted(
                prefix_rows,
                tokens.len().saturating_sub(prefix_rows)
            ),
            "cue fold of {prefix_rows} + {} rows is outside the served shape",
            tokens.len().saturating_sub(prefix_rows)
        );
        let mut lanes = self.forward_gpu_last_logits_joint(
            &[JointPrefillLane {
                slot_id,
                tokens,
                positions_flat,
                shares_prefix: false,
                fold: Some((prefix_rows, boundary_len)),
                image: Some(image),
            }],
            0,
            kv_cache,
            dflash_capture,
        )?;
        let lane = lanes
            .pop()
            .ok_or_else(|| anyhow!("the folded forward returned no lane"))?;
        let (boundary_logits, boundary, boundary_wall) = lane
            .boundary
            .ok_or_else(|| anyhow!("the folded forward returned no checkpoint"))?;
        Ok(FoldedPrefill {
            logits: lane.logits,
            boundary_logits,
            boundary,
            boundary_wall,
        })
    }

    /// Rows of the joint forward over `lanes` sharing `shared_rows` rows.
    pub(crate) fn joint_prefill_rows(lanes: &[JointPrefillLane<'_>], shared_rows: usize) -> usize {
        shared_rows
            + lanes
                .iter()
                .map(|lane| lane.tokens.len() - if lane.shares_prefix { shared_rows } else { 0 })
                .sum::<usize>()
    }

    /// One prompt-prefill forward over the pending chunks of several slots
    /// ([`super::prefill_joint`]). Each lane's cache rows and cursors,
    /// DeltaNet state, checkpoint, captured target-layer rows and logits
    /// are what its own forward(s) over its chunk produce, bit for bit.
    ///
    /// The lanes marked `shares_prefix` start with the same `shared_rows`
    /// tokens at the same positions on a cold slot (the caller has checked
    /// the slots; the tokens and positions are compared here); those rows
    /// are computed once. `dflash_capture` is a session over the forward's
    /// [`Self::joint_prefill_rows`] rows; [`JointPrefillOutput::forward_rows`]
    /// maps a lane's rows into it. The caller opens the prefill scope and
    /// has checked [`Self::prefill_fold_exact`].
    pub(crate) fn forward_gpu_last_logits_joint(
        &self,
        lanes: &[JointPrefillLane<'_>],
        shared_rows: usize,
        kv_cache: &mut HybridKvCache,
        dflash_capture: Option<
            &mut crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession,
        >,
    ) -> Result<Vec<JointPrefillOutput>> {
        use super::prefill_joint::{JointRequest, LaneBoundary, LaneRequest};
        ensure!(!lanes.is_empty(), "a joint prefill needs a lane");
        for (index, lane) in lanes.iter().enumerate() {
            ensure!(
                lane.positions_flat.len() == 4 * lane.tokens.len(),
                "joint prefill lane {index}: {} positions for {} rows",
                lane.positions_flat.len(),
                lane.tokens.len()
            );
            ensure!(
                !lane.shares_prefix || (shared_rows > 0 && lane.tokens.len() > shared_rows),
                "joint prefill lane {index}: {} rows cannot share a prefix of {shared_rows}",
                lane.tokens.len()
            );
        }
        // The shared rows are the first sharing lane's; every other sharing
        // lane must start with the same tokens at the same positions.
        let donor = lanes.iter().find(|lane| lane.shares_prefix);
        ensure!(
            donor.is_some() == (shared_rows > 0),
            "joint prefill: a shared prefix of {shared_rows} rows and {} sharing lanes",
            lanes.iter().filter(|lane| lane.shares_prefix).count()
        );
        fn shared_axis<'a>(lane: &JointPrefillLane<'a>, axis: usize, shared: usize) -> &'a [i32] {
            let rows = lane.tokens.len();
            &lane.positions_flat[axis * rows..axis * rows + shared]
        }
        let shared_positions =
            |lane: &JointPrefillLane<'_>, axis: usize| shared_axis(lane, axis, shared_rows).to_vec();
        if let Some(donor) = donor {
            for (index, lane) in lanes.iter().enumerate() {
                ensure!(
                    !lane.shares_prefix
                        || (lane.tokens[..shared_rows] == donor.tokens[..shared_rows]
                            && (0..4).all(|axis| {
                                shared_positions(lane, axis) == shared_positions(donor, axis)
                            })),
                    "joint prefill lane {index} does not start with the shared prefix"
                );
            }
        }
        let total = Self::joint_prefill_rows(lanes, shared_rows);
        let own = |lane: &JointPrefillLane<'_>| if lane.shares_prefix { shared_rows } else { 0 };
        let mut tokens = Vec::with_capacity(total);
        if let Some(donor) = donor {
            tokens.extend_from_slice(&donor.tokens[..shared_rows]);
        }
        for lane in lanes {
            tokens.extend_from_slice(&lane.tokens[own(lane)..]);
        }
        let mut positions = Vec::with_capacity(4 * total);
        for axis in 0..4 {
            if let Some(donor) = donor {
                positions.extend_from_slice(shared_axis(donor, axis, shared_rows));
            }
            for lane in lanes {
                let rows = lane.tokens.len();
                positions
                    .extend_from_slice(&lane.positions_flat[axis * rows + own(lane)..(axis + 1) * rows]);
            }
        }
        let mut images = Vec::with_capacity(lanes.len());
        let mut request_lanes = Vec::with_capacity(lanes.len());
        for lane in lanes {
            let image = match (lane.fold, lane.image.as_ref()) {
                (Some(_), Some(image)) => Some(image.clone()),
                (Some(_), None) => Some(
                    kv_cache
                        .boundary_anchor_image()
                        .context("joint prefill checkpoint image")?,
                ),
                (None, None) => None,
                (None, Some(_)) => {
                    return Err(anyhow!("joint prefill: checkpoint storage without a fold"))
                }
            };
            request_lanes.push(LaneRequest {
                slot: lane.slot_id,
                rows: lane.tokens.len() as u32,
                shares_prefix: lane.shares_prefix,
                boundary: lane.fold.zip(image.clone()).map(|((prefix_rows, _), image)| {
                    LaneBoundary {
                        prefix_rows: prefix_rows as u32,
                        image,
                    }
                }),
            });
            images.push(image);
        }
        let request = JointRequest {
            shared_rows: shared_rows as u32,
            lanes: request_lanes,
        };
        let first_slot = lanes[0].slot_id;
        let (last_logits, lane_logits) = super::prefill_joint::with_request(request, || {
            match dflash_capture {
                Some(capture) => self
                    .forward_gpu_last_logits_with_hidden_dflash(
                        &tokens,
                        &positions,
                        kv_cache,
                        Some(capture),
                        first_slot,
                    )
                    .map(|(logits, _hidden)| logits),
                None => self.forward_gpu_last_logits(&tokens, &positions, kv_cache, first_slot),
            }
        })?;
        let mut last_logits = Some(last_logits);
        let mut own_first = shared_rows;
        let mut outputs = Vec::with_capacity(lanes.len());
        let last_lane = lanes.len() - 1;
        for (index, ((lane, logits), image)) in
            lanes.iter().zip(lane_logits).zip(images).enumerate()
        {
            let boundary = match (lane.fold, image, logits.boundary) {
                (Some((_, boundary_len)), Some(image), Some(boundary_logits)) => {
                    let assembling = std::time::Instant::now();
                    let anchor = kv_cache
                        .slot_anchor_at_boundary(lane.slot_id, boundary_len, image)
                        .context("joint prefill checkpoint");
                    Some((boundary_logits, anchor, assembling.elapsed()))
                }
                (None, None, None) => None,
                _ => return Err(anyhow!("joint prefill lane {index}: checkpoint mismatch")),
            };
            let logits = if index == last_lane {
                last_logits
                    .take()
                    .ok_or_else(|| anyhow!("joint prefill: last-row logits are missing"))?
            } else {
                logits.last
            };
            ensure!(
                logits.len() == self.cfg.vocab_size as usize,
                "joint prefill lane {index}: {} logits",
                logits.len()
            );
            let lane_shared = own(lane);
            outputs.push(JointPrefillOutput {
                logits,
                boundary,
                own_first,
                shared_rows: lane_shared,
            });
            own_first += lane.tokens.len() - lane_shared;
        }
        Ok(outputs)
    }

    /// ADR-034 task #78 Step 3c.A.2 (2026-05-21) — embed tokens to a
    /// fresh GPU F32 buffer of shape `[tokens.len(), hidden_size]`.
    ///
    /// Public wrapper around the module-private `embed_tokens_gpu` helper.
    /// Used by the Qwen35-side DFlash orchestrator (Step 3c.B) to build
    /// the drafter's input block `[last_token, mask × K]` before calling
    /// `dispatch_dflash_model_forward`.
    ///
    /// Errors:
    ///   * `tokens` is empty.
    ///   * Any `tokens[i]` exceeds the embed table's vocab size.
    ///   * GPU upload failure.
    ///
    /// GGUF-backed models gather directly from their conversion-emitted
    /// native table. Qwen does not apply a post-gather scale.
    pub fn embed_tokens_gpu(&self, tokens: &[u32]) -> Result<MlxBuffer> {
        self.ensure_gpu_cache_primed()?;
        self.with_gpu_cache_mut(|device, registry| {
            self.embed_tokens_gpu_in_context(tokens, device, registry)
        })
    }

    /// Context-aware form of [`Self::embed_tokens_gpu`] for callers already
    /// executing inside [`Self::with_gpu_cache_mut`]. This avoids recursively
    /// borrowing the global GPU cache while keeping speculative and ordinary
    /// inference on the same exact native embedding route.
    pub(crate) fn embed_tokens_gpu_in_context(
        &self,
        tokens: &[u32],
        device: &MlxDevice,
        registry: &mut KernelRegistry,
    ) -> Result<MlxBuffer> {
        if tokens.is_empty() {
            return Err(anyhow!(
                "embed_tokens_gpu_in_context: tokens must be non-empty"
            ));
        }
        let cfg = &self.cfg;
        // Codex /cfa (cont. 40): the underlying io_heads::embed_tokens
        // uses `assert!` / `assert_eq!` for table shape + token range
        // (io_heads.rs:35 / io_heads.rs:48). Convert those to explicit
        // Result-returning checks here so a public-API caller does not
        // observe panics.
        let h = cfg.hidden_size as usize;
        if h == 0 {
            return Err(anyhow!("embed_tokens_gpu: cfg.hidden_size must be > 0"));
        }
        let embed_vocab = if let Some(native) = self.token_embd_native.as_ref() {
            ensure!(
                self.token_embd.is_empty(),
                "embed_tokens_gpu_in_context: native and F32 embedding tables are both populated"
            );
            ensure!(
                native.info.cols == h,
                "embed_tokens_gpu_in_context: native embedding cols {} != hidden_size {h}",
                native.info.cols
            );
            native.info.rows
        } else {
            ensure!(
                self.token_embd.len() % h == 0,
                "embed_tokens_gpu_in_context: token_embd.len()={} not divisible by hidden_size={h}",
                self.token_embd.len()
            );
            self.token_embd.len() / h
        };
        if embed_vocab == 0 {
            return Err(anyhow!(
                "embed_tokens_gpu_in_context: token_embd is empty (vocab=0)"
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= embed_vocab {
                return Err(anyhow!(
                    "embed_tokens_gpu_in_context: tokens[{}]={} out of range (embed_vocab={})",
                    i,
                    tok,
                    embed_vocab,
                ));
            }
        }
        embed_tokens_gpu(
            tokens,
            &self.token_embd,
            self.token_embd_native.as_ref(),
            cfg.vocab_size,
            cfg.hidden_size,
            device,
            registry,
        )
    }

    /// ADR-034 task #78 Step 3c.A.3 (2026-05-21) — apply target's
    /// `lm_head` (in its recorded GGML representation) to a pre-normed
    /// host-side hidden buffer and return per-position argmaxes.
    ///
    /// Use case: the DFlash drafter produces `h_final` (already passed
    /// through the drafter's own final_norm). The orchestrator needs
    /// to convert each row of `h_final` to a target-vocab argmax by
    /// running ONLY the target's lm_head (skipping target's final_norm,
    /// which would double-norm). This matches
    /// `MlxModelWeights::per_position_argmax_from_hidden_opt(_,
    /// apply_final_norm=false, _)`.
    ///
    /// Layout:
    ///   * `host` is `[n_pos, hidden_size]` row-major F32.
    ///   * Returns `Vec<u32>` length `n_pos` — one argmax per row.
    ///
    /// Errors:
    ///   * `host.len() != n_pos * hidden_size`.
    ///   * `n_pos == 0`.
    ///   * Any GPU dispatch / download failure.
    ///
    /// The math is equivalent to taking `forward_gpu_with_hidden`'s logits for
    /// the same hidden row because both paths dispatch the same native output
    /// projection with the same recorded GGML type and inputs.
    pub fn per_position_argmax_from_normed_hidden(
        &self,
        host: &[f32],
        n_pos: u32,
    ) -> Result<Vec<u32>> {
        let hs = self.cfg.hidden_size as usize;
        let vocab = self.cfg.vocab_size as usize;
        let expected = (n_pos as usize) * hs;
        if n_pos == 0 {
            return Err(anyhow!(
                "per_position_argmax_from_normed_hidden: n_pos must be > 0"
            ));
        }
        if host.len() != expected {
            return Err(anyhow!(
                "per_position_argmax_from_normed_hidden: host.len()={} != n_pos({}) * hidden_size({}) = {}",
                host.len(),
                n_pos,
                hs,
                expected,
            ));
        }
        self.ensure_gpu_cache_primed()?;
        // Borrow the device, registry, and native output head from the
        // thread-local cache. The borrow is scoped to the closure so
        // it's released before any subsequent forward call would
        // need it.
        let logits_f32 = GPU_CACHE.with(|cell| -> Result<Vec<f32>> {
            let mut guard = cell.borrow_mut();
            let cache = guard.as_mut().ok_or_else(|| {
                anyhow!(
                    "per_position_argmax_from_normed_hidden: GPU_CACHE not initialized"
                )
            })?;
            ensure!(
                gpu_cache_matches_model(cache, self),
                "per_position_argmax_from_normed_hidden: GPU_CACHE belongs to a different Qwen35Model"
            );
            let device = &cache.device;
            let registry = &mut cache.registry;
            let lm_head = &cache.output_head.lm_head;
            let lm_head_ggml_type = cache.output_head.lm_head_ggml_type;
            // Upload host hidden to a fresh GPU buffer of the right
            // shape. NOT pooled — the buffer is consumed once and
            // dropped at end of scope.
            let input = upload_f32(host, device)
                .context("per_position_argmax_from_normed_hidden: upload host hidden")?;
            // Encode + commit lm_head only (no rms_norm — caller has
            // already applied drafter's own final_norm).
            let mut enc = device
                .command_encoder().map(crate::inference::native_observation::encoder)
                .context("per_position_argmax_from_normed_hidden: command_encoder")?;
            let logits_buf = apply_linear_projection_f32_with_ggml_type(
                &mut enc,
                registry,
                device,
                &input,
                lm_head,
                lm_head_ggml_type,
                n_pos,
                hs as u32,
                vocab as u32,
            )
            .context("per_position_argmax_from_normed_hidden: lm_head projection")?;
            enc.commit_and_wait_labeled("per_position_argmax_from_normed_hidden")
                .context("per_position_argmax_from_normed_hidden: commit_and_wait")?;
            // Download logits to host F32 then drop the GPU buffer.
            let logits = download_f32(&logits_buf)
                .context("per_position_argmax_from_normed_hidden: download_f32 logits")?;
            let expected_logits = (n_pos as usize) * vocab;
            ensure!(
                logits.len() == expected_logits,
                "per_position_argmax_from_normed_hidden: downloaded logits len {} != {} * {} = {}",
                logits.len(),
                n_pos,
                vocab,
                expected_logits,
            );
            Ok(logits)
        })?;
        // CPU argmax per row. Single-pass linear scan; matches the
        // semantics used in Qwen35DFlashTarget::forward_decode_verify_batched
        // and MlxModelWeights' per-position argmax path.
        let mut argmaxes = Vec::with_capacity(n_pos as usize);
        for row in logits_f32.chunks_exact(vocab) {
            let mut best_idx = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = i as u32;
                }
            }
            argmaxes.push(best_idx);
        }
        Ok(argmaxes)
    }

    /// Eagerly initialize `GPU_CACHE` if not already primed. SpecDecode
    /// calls this BEFORE its first `HybridKvCache::new` so the kv_cache
    /// is allocated against the same `MlxDevice` the verifier uses;
    /// otherwise mixing two residency-enabled devices triggers
    /// "MlxBufferPool cannot mix residency-enabled devices".
    ///
    /// Idempotent: returns immediately if the cache already belongs to
    /// this model. Performs the same one-time weight upload that
    /// `forward_gpu_impl` does on its first call.
    pub fn ensure_gpu_cache_primed(&self) -> Result<()> {
        let pool_operation = super::decode_pool::profile::Operation::enter(self as *const _ as usize)?;
        let self_ptr = self as *const _ as *const ();
        GPU_CACHE.with(|cell| -> Result<()> {
            let mut cache = cell.borrow_mut();
            if cache
                .as_ref()
                .map_or(true, |cache| !gpu_cache_matches_model(cache, self))
            {
                super::decode_pool::profile::before_device_creation(self as *const _ as usize)?;
                let device = MlxDevice::new().context("ensure_gpu_cache_primed: MlxDevice::new")?;
                super::decode_pool::profile::bind(self as *const _ as usize, &device)?;
                let mut registry = new_model_registry(self)?;
                mlx_native::ops::flash_attn_prefill::register(&mut registry);
                // Register flash_attn_vec for decode-path SDPA instead of the
                // single-threadgroup serial kernel previously used here.
                mlx_native::ops::flash_attn_vec::register(&mut registry);
                // Wedge-4c.5: register the LM-side image-token residual
                // add shader. Idempotent: safe to call on every primed
                // path; non-Qwen3-VL chats simply never dispatch the
                // kernel (deepstack=None gates the call).
                crate::inference::vision::image_token_residual_add
                    ::register_image_token_residual_add_shader(&mut registry);
                // Wave 5b.8 profiling — keep `UploadWeights` accounting in the
                // primed path too, now that ADR-013 P19 H12 has lifted this
                // to the model-load-time call site.
                let layer_weights = {
                    let _t = super::wave5b8_profile::Section::start(
                        super::wave5b8_profile::SectionKind::UploadWeights,
                    );
                    self.upload_layer_weights_gpu(&device)?
                };
                let (lm_head, lm_head_ggml_type) =
                    self.materialize_output_head_weight(&device)?;
                let output_head = OutputHeadGpu {
                    norm_w: upload_f32_weight(&self.output_norm, &device)
                        .context("upload output_norm")?,
                    lm_head,
                    lm_head_ggml_type,
                    prepared_m32: Default::default(),
                };

                // ADR-033 §Pi Task #20 iter 11 (2026-05-23) — prewarm hot
                // Metal pipelines.  Moves first-call JIT/PSO-creation cost
                // (~40ms × first FA layer + ~40ms × first FFN layer = ~80ms
                // of the 221ms prefill at Qwen3.6 35B-A3B Q4_0 MoE pp553)
                // out of the prefill hot path and into the model-load window
                // where 3.3s is already being spent.
                //
                // Opt-out via HF2Q_PIPELINE_PREWARM=0 / false / off.
                let prewarm_off = matches!(
                    std::env::var("HF2Q_PIPELINE_PREWARM").as_deref(),
                    Ok("0") | Ok("false") | Ok("off"),
                );
                if !prewarm_off {
                    let prewarm_start = std::time::Instant::now();
                    // Curated hot-path kernel list — ONLY kernels using
                    // `registry.get_pipeline(...)` without function constants.
                    //
                    // CRITICAL: kernels that declare `[[function_constant(N)]]`
                    // without a default REQUIRE specialization at pipeline
                    // creation. Building them without constants triggers a
                    // Metal `validateWithDevice:` assertion which ABORTS the
                    // process (not recoverable via Rust Result). The list
                    // below is verified by grep: each kernel name is reached
                    // from a `registry.get_pipeline("name", ...)` call site,
                    // NOT a `get_pipeline_with_constants` site.
                    //
                    // Trade-off: most of the heavy mm/mv/mm_id matmul cost
                    // lives behind get_pipeline_with_constants (sizeable
                    // function-constant fan-out for `simd_groups`, dst dim,
                    // etc.), so this prewarm cannot eliminate that JIT.
                    // What it CAN do is move the source-compile + PSO cost
                    // for the simpler glue kernels (silu, norm, residual)
                    // into the load window. End-to-end impact: bounded.
                    let hot_kernels: &[&str] = &[
                        // SiLU (FFN element-wise)
                        "silu_mul_f32",
                        // Fused head/norm/rope (Q/K projection + per-head
                        // norm + IMROPE in one dispatch)
                        "fused_head_norm_rope_f32",
                        "fused_head_norm_rope_bf16",
                        "fused_head_norm_rope_batch_bf16",
                        // RMS-norm utility variants
                        "rms_norm_f32_triple",
                        "rms_norm_no_scale_bf16",
                        // MoE routing softmax + topk (no constants)
                        "moe_softmax_topk_f32",
                        // MoE final weighted reduction (no constants)
                        "moe_weighted_reduce_f32",
                        // Fused residual + norm (no constants)
                        "fused_residual_norm_bf16",
                        // Linear-attention chunk helper (no constants)
                        "compute_g_beta_f32",
                        // ADR-033 §Pi Task #20 iter 13 — MoE matmul kernels.
                        // Dispatched via plain get_pipeline at
                        // quantized_matmul_id_ggml.rs:1385 (no function
                        // constants). These are the BIGGEST cold-start
                        // costs in MoE FFN prefill — each first call
                        // takes ~40ms. Worth adding to prewarm.
                        "kernel_mul_mm_id_q4_0_f32",
                        "kernel_mul_mm_id_q4_0_tensor_f32",
                        "kernel_mul_mm_id_q8_0_f32",
                        "kernel_mul_mm_id_q8_0_tensor_f32",
                        "kernel_mul_mm_id_q4_K_f32",
                        "kernel_mul_mm_id_q4_K_tensor_f32",
                        "kernel_mul_mm_id_q5_K_f32",
                        "kernel_mul_mm_id_q5_K_tensor_f32",
                        "kernel_mul_mm_id_q6_K_f32",
                        "kernel_mul_mm_id_q6_K_tensor_f32",
                        // mm_id map0 — preprocesses the routing table.
                        // Dispatched plain at line 1330. Two top_k variants
                        // for MoE (top_k=8 routed) + (top_k=1 down).
                        "kernel_mul_mm_id_map0_ne20_1",
                        "kernel_mul_mm_id_map0_ne20_8",
                        // Compact-schedule (default) variants of the same
                        // mm_id kernels and map0 (ADR-063 Q4-GEMMA-PREFILL-MOE).
                        "kernel_mul_mm_id_q4_0_f32_c",
                        "kernel_mul_mm_id_q4_0_tensor_f32_c",
                        "kernel_mul_mm_id_q8_0_f32_c",
                        "kernel_mul_mm_id_q8_0_tensor_f32_c",
                        "kernel_mul_mm_id_q4_K_f32_c",
                        "kernel_mul_mm_id_q4_K_tensor_f32_c",
                        "kernel_mul_mm_id_q5_K_f32_c",
                        "kernel_mul_mm_id_q5_K_tensor_f32_c",
                        "kernel_mul_mm_id_q6_K_f32_c",
                        "kernel_mul_mm_id_q6_K_tensor_f32_c",
                        "kernel_mul_mm_id_map0c_ne20_1",
                        "kernel_mul_mm_id_map0c_ne20_8",
                    ];
                    let warmed = registry.prewarm_pipelines(device.metal_device(), hot_kernels);

                    // ADR-033 §Pi Task #20 iter 12 (2026-05-23) — prewarm
                    // flash_attn_prefill_bf16_d256 with the production
                    // constants. The shader uses 5 bool function constants
                    // (200=align_q, 201=align_k, 300=has_mask, 301=do_causal,
                    // 303=has_blk). For Qwen3.5/3.6 prefill the static
                    // settings are has_mask=false, do_causal=true, has_blk=false.
                    // The (align_q, align_k) pair depends on seq_len padding
                    // and is not known at load time, so prewarm both
                    // combinations production may use.
                    let fa_entries: &[(&str, &[(usize, bool)])] = &[
                        (
                            "flash_attn_prefill_bf16_d256",
                            &[
                                (200, false), // align_q=false (seq may be unaligned)
                                (201, false), // align_k=false
                                (300, false), // has_mask=false (do_causal handles it)
                                (301, true),  // do_causal=true (prefill from 0)
                                (303, false), // has_blk=false (no sliding-window blk in standard prefill)
                            ],
                        ),
                        (
                            "flash_attn_prefill_bf16_d256",
                            &[
                                (200, true), // align_q=true (seq aligned to NQ tile)
                                (201, true),
                                (300, false),
                                (301, true),
                                (303, false),
                            ],
                        ),
                    ];
                    let fa_warmed = registry.prewarm_pipelines_with_bool_constants(
                        device.metal_device(),
                        fa_entries,
                    );

                    let gqa_q2_warmed = if !crate::debug::INVESTIGATION_ENV.use_dense
                        && super::gqa_q2_policy::gqa_q2_mode()
                            != super::gqa_q2_policy::GqaQ2Mode::Off
                        && self.cfg.head_dim == 256
                        && self.cfg.num_key_value_heads > 0
                        && self.cfg.num_attention_heads % self.cfg.num_key_value_heads == 0
                        && (self.cfg.num_attention_heads / self.cfg.num_key_value_heads) % 2 == 0
                    {
                        let codebook_bits =
                            match crate::debug::INVESTIGATION_ENV.tq_codebook_bits {
                                bits @ (5 | 6 | 8) => bits,
                                _ => 8,
                            };
                        mlx_native::ops::flash_attn_vec_tq_hb::prewarm_gqa_tile(
                            &mut registry,
                            device.metal_device(),
                            codebook_bits,
                            mlx_native::ops::flash_attn_vec_tq_hb::GqaTile::Q2,
                        )
                        .context("prewarm Qwen GQA-cooperative TQ-HB Q2 pipeline")?;
                        true
                    } else {
                        false
                    };

                    if std::env::var("HF2Q_PIPELINE_PREWARM_LOG").as_deref() == Ok("1") {
                        eprintln!(
                            "[prewarm] warmed {} / {} no-const kernels + {} / {} fa-prefill variants + gqa_q2={} in {:.2}ms",
                            warmed,
                            hot_kernels.len(),
                            fa_warmed,
                            fa_entries.len(),
                            gqa_q2_warmed,
                            prewarm_start.elapsed().as_secs_f64() * 1000.0,
                        );
                    }
                }

                let prepared_scratch = super::prepared_scratch::ExecutionScratch::new(
                    &device, prepared_execution_scratch_bytes(&self.cfg, &layer_weights, &output_head)?,
                );
                *cache = Some(ForwardGpuCache {
                    model_ptr: self_ptr,
                    device,
                    registry,
                    layer_weights,
                    output_head,
                    prepared_scratch,
                    decode_bufs: None,
                });
            }
            Ok(())
        })?;
        pool_operation.complete()?;
        Ok(())
    }

    /// Run a closure with mutable access to the verifier's cached GPU
    /// device + kernel registry. SpecDecode uses this so the MTP draft
    /// block runs on the SAME `MlxDevice` as the verifier — the global
    /// `MlxBufferPool` rejects mixing residency-enabled devices, so a
    /// second `MlxDevice::new()` causes "cannot mix residency-enabled
    /// devices" at the first MTP forward_draft alloc.
    ///
    /// Caller must have invoked `ensure_gpu_cache_primed` (or any
    /// `forward_gpu*` method) at least once on this model first.
    pub fn with_gpu_cache_mut<R>(
        &self,
        f: impl FnOnce(&MlxDevice, &mut KernelRegistry) -> Result<R>,
    ) -> Result<R> {
        let pool_operation = super::decode_pool::profile::Operation::enter(self as *const _ as usize)?;
        let result = GPU_CACHE.with(|cell| -> Result<R> {
            let mut guard = cell.borrow_mut();
            let cache = guard
                .as_mut()
                .ok_or_else(|| anyhow!("with_gpu_cache_mut: GPU_CACHE not initialized; call ensure_gpu_cache_primed first"))?;
            ensure!(
                gpu_cache_matches_model(cache, self),
                "with_gpu_cache_mut: GPU_CACHE belongs to a different Qwen35Model"
            );
            let _prepared_scratch = cache.prepared_scratch.enter(&cache.device)?;
            f(&cache.device, &mut cache.registry)
        })?;
        pool_operation.complete()?;
        Ok(result)
    }

    /// Drop this thread's GPU cache if it belongs to this model, and return
    /// its buffers to the system.
    ///
    /// The cache is per thread, and everything it creates at upload (BF16
    /// copies, the staged MoE planes) exists once per cache. A thread that
    /// primed it only to provision something, and then hands the model to
    /// another thread, releases it here so those buffers are not resident
    /// twice. Buffers the model itself owns are untouched.
    ///
    /// Dropping a buffer only stages its removal from the device's Metal
    /// residency set; the set keeps the allocation until its next commit,
    /// which a thread that encodes nothing further never issues. An empty
    /// command buffer is therefore committed on the cache's device, which
    /// flushes the staged removals.
    pub fn release_gpu_cache(&self) -> Result<()> {
        let released = GPU_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if cache
                .as_ref()
                .is_some_and(|cache| cache.model_ptr == self as *const _ as *const ())
            {
                cache.take()
            } else {
                None
            }
        });
        let Some(cache) = released else {
            return Ok(());
        };
        let device = cache.device.clone();
        drop(cache);
        // The cache is gone from the thread, so a settle that fails here
        // would leave nothing for the thread's owner to find: it goes on the
        // thread's record, whatever error the caller reports first.
        crate::inference::device_settle::settle_or_record(&device)
    }

    /// Drop the GPU weight cache of this thread, whichever model it was
    /// built for, and return the device it was built on. A thread that held
    /// a model and is done with it (the worker thread at its end, the
    /// loading thread once the model is with its worker) calls this; the
    /// returned device still needs `device_settle::settle`, after
    /// everything else that drops buffers of that model has run.
    pub(crate) fn take_thread_gpu_cache() -> Option<MlxDevice> {
        let cache = GPU_CACHE.with(|cell| cell.borrow_mut().take())?;
        let device = cache.device.clone();
        drop(cache);
        Some(device)
    }

    /// Shared-expert blocks used by prefill while live-tile decode uses its
    /// separate products, and the raw output head. Canonical routed planes
    /// are model-owned; obsolete routed GGUF aliases must never be retained.
    pub(crate) fn prefill_only_weights(&self) -> Result<Vec<MlxBuffer>> {
        GPU_CACHE.with(|cell| -> Result<Vec<MlxBuffer>> {
            let guard = cell.borrow();
            let cache = guard.as_ref().ok_or_else(|| {
                anyhow!("prefill_only_weights: GPU_CACHE not initialized; call ensure_gpu_cache_primed first")
            })?;
            ensure!(
                gpu_cache_matches_model(cache, self),
                "prefill_only_weights: GPU_CACHE belongs to a different Qwen35Model"
            );
            let mut buffers = Vec::new();
            for layer in &cache.layer_weights {
                let (LayerWeightsGpu::FullAttn { ffn, .. } | LayerWeightsGpu::LinearAttn { ffn, .. }) =
                    layer;
                let FfnWeightsGpu::MoeQ(weights) = ffn else {
                    continue;
                };
                if weights.live_tiles.is_some() && weights.dense_storage.is_native() {
                    buffers.extend([
                        weights.shared_gate.clone(),
                        weights.shared_up.clone(),
                        weights.shared_down.clone(),
                    ]);
                }
            }
            buffers.push(cache.output_head.lm_head.clone());
            Ok(buffers)
        })
    }

    /// GPU forward + per-layer activation capture for ADR-012 P9b
    /// activation-aware DWQ. Mirrors `forward_gpu` exactly but downloads
    /// the residual stream `hidden` to F32 CPU memory at the START
    /// (layer_inputs) and END (layer_outputs) of each layer iteration.
    /// Returns the same `[seq_len * vocab_size]` logits as forward_gpu;
    /// writes per-layer captures into `out_activations`.
    ///
    /// This is the no-fallback GPU path — runs at production GPU
    /// `quantized_matmul_ggml` speeds (~50–100× the CPU forward) so
    /// activation calibration on apex MoE no longer requires F32-
    /// expanding the experts (~128 GB) into RAM. Mantra-aligned: pure
    /// excellence, no shortcuts, no F32-MoE hack.
    pub fn forward_gpu_with_capture(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        out_activations: &mut LayerActivations,
    ) -> Result<Vec<f32>> {
        self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            Some(ForwardCapture::Activations(out_activations)),
            None,
            OutputHeadMode::All,
            &[],
            None,
            None,
            None,
            None,
            // ADR-040 Phase B4a: activation-capture path is calibration-
            // tooling and stays at slot 0 (no multi-slot calibration
            // workflow today).
            SlotId(0),
            None,
        )
    }

    /// ADR-054 per-family calibration capture (#300): prefill-only capture
    /// of the complete post-layer residual `hidden` (the exact tensor the
    /// `residual_stream_post_layer` steering mutates at the layer-loop
    /// tail) at `layer`, last sequence position, as a host-side f32
    /// `[hidden]` row. The output head is skipped (`EmbedLast` — final
    /// RMSNorm only, no lm_head projection). One fresh cache per prompt is
    /// the caller's contract (the calibration-pipeline discipline).
    /// Parity-pinned against `LayerActivations::layer_outputs` at the same
    /// layer/position so this cheap single-row path cannot drift from the
    /// reference per-layer capture.
    pub fn forward_gpu_capture_residual_layer(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        layer: usize,
        slot_id: SlotId,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            layer < self.cfg.num_hidden_layers as usize,
            "Qwen calibration capture layer {layer} out of range (num_layers={})",
            self.cfg.num_hidden_layers
        );
        let mut captured = Vec::new();
        let _ = self.forward_gpu_impl(
            tokens,
            positions_flat,
            kv_cache,
            None,
            None,
            OutputHeadMode::EmbedLast,
            &[],
            None,
            None,
            None,
            None,
            slot_id,
            Some(ResidualLayerCapture {
                layer,
                out: &mut captured,
            }),
        )?;
        anyhow::ensure!(
            !captured.is_empty(),
            "Qwen calibration residual capture did not fire (target layer never reached?)"
        );
        Ok(captured)
    }

    /// [`Self::forward_gpu_run`]; when it fails, the device queue is drained
    /// before the error reaches the caller. A forward commits command
    /// buffers without a wait (stages of a layer; whole layers with
    /// `HF2Q_QWEN_PREFILL_WAIT_LAYERS` above 1) that write the slot's cache
    /// rows and recurrent state, and the callers of a failed forward reset
    /// and reuse its slots from the host: those writes must have landed
    /// before the reset, or they land on the next conversation's state.
    #[allow(clippy::too_many_arguments)]
    fn forward_gpu_impl(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        capture: Option<ForwardCapture<'_>>,
        hidden_out: Option<&mut Option<MlxBuffer>>,
        output_head_mode: OutputHeadMode,
        soft_tokens: &[crate::serve::forward_prefill::SoftTokenInjection<'_>],
        deepstack: Option<&crate::serve::forward_prefill::DeepstackInjection<'_>>,
        topk_out: Option<&mut Option<(Vec<u32>, Vec<f32>)>>,
        nextn_hidden_out: Option<&mut Option<MlxBuffer>>,
        logits_buffer_out: Option<&mut Option<MlxBuffer>>,
        slot_id: SlotId,
        residual_capture: Option<ResidualLayerCapture<'_>>,
    ) -> Result<Vec<f32>> {
        // Every command buffer a multi-row forward commits without a wait
        // is kept from its first submission (the embedding) on, at every
        // wait cadence.
        // Test-executable state custody also checks the original one-row owners.
        // The production one-row submission policy is unchanged.
        let submitted = super::encoder_stage::SubmittedCommands::open(tokens.len() > 1);
        // Segment views retain the shared FA/projection/history roots through
        // the checked settle below, including early errors from the layer loop.
        let mut joint_scratch = Vec::new();
        let result = self.forward_gpu_run(
            tokens,
            positions_flat,
            kv_cache,
            capture,
            hidden_out,
            output_head_mode,
            soft_tokens,
            deepstack,
            topk_out,
            nextn_hidden_out,
            logits_buffer_out,
            slot_id,
            residual_capture,
            &mut joint_scratch,
        );
        // Settle what the forward still keeps before either result leaves:
        // the commands of its last window (a forward whose output head is
        // fused into the last layer's command buffer waits for that one
        // alone), and whatever a failed forward had committed. A failed
        // command buffer is the forward's error even when the host saw
        // another error or none: it is what the worker fail-stops on.
        let settled = super::encoder_stage::settle_submitted()
            .context("command buffers settled at the end of the forward");
        drop(submitted);
        let result = match (result, settled) {
            (result, Ok(())) => result,
            (Ok(_), Err(gpu)) => Err(gpu),
            (Err(host), Err(gpu)) => Err(gpu.context(format!(
                "the forward had already failed on the host: {host:#}"
            ))),
        };
        if result.is_err() {
            drain_after_failed_forward();
        }
        drop(joint_scratch);
        // The queue is drained (the forward's last wait, the settle above
        // and, after an error, the drain): the buffers served outside the
        // pool have no user in flight. The reset that takes the pooled ones
        // back is the next forward's or the next decode step's; the caps
        // apply through it and end there.
        super::decode_pool::release_overflow();
        super::decode_pool::end_caps_at_next_reset();
        result
    }

    fn forward_gpu_run(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        mut capture: Option<ForwardCapture<'_>>,
        mut hidden_out: Option<&mut Option<MlxBuffer>>,
        output_head_mode: OutputHeadMode,
        soft_tokens: &[crate::serve::forward_prefill::SoftTokenInjection<'_>],
        deepstack: Option<&crate::serve::forward_prefill::DeepstackInjection<'_>>,
        topk_out: Option<&mut Option<(Vec<u32>, Vec<f32>)>>,
        mut nextn_hidden_out: Option<&mut Option<MlxBuffer>>,
        mut logits_buffer_out: Option<&mut Option<MlxBuffer>>,
        // ADR-040 Phase B4a (2026-05-23): multi-seq KV slot identity.
        // `SlotId(0)` reads/writes `current_len[0]` and is byte-identical
        // to the pre-ADR-040 single-seq path; `SlotId(N>0)` rebases the
        // per-layer cursor reads/writes to `current_len[N]` (CPU-side
        // cursor lift only; GPU-side KV-buffer slot rebasing lands in
        // Phase B4a-cont alongside the kernel-dispatcher slot-offset
        // plumbing — see ADR-040 §6.1.4).  Bounds-checked here at the
        // top of `forward_gpu_impl` so every public entry (forward_gpu,
        // forward_gpu_with_hidden, the soft-tokens / deepstack / capture
        // variants gated to SlotId(0) for B4a) gets the same fail-loud
        // SlotOutOfRange diagnostic.
        slot_id: SlotId,
        // ADR-054 per-family calibration (#300): optional single-layer
        // post-layer residual capture at the layer-loop tail. `None` on
        // every existing path — the read arm is gated on the target layer
        // and off otherwise.
        mut residual_capture: Option<ResidualLayerCapture<'_>>,
        joint_scratch: &mut Vec<JointSegmentScratch>,
    ) -> Result<Vec<f32>> {
        let _native_input = crate::inference::native_observation::qwen_input(
            "qwen35.forward.actual_tokens",slot_id.0,tokens.len(),positions_flat);
        let pool_operation = super::decode_pool::profile::Operation::enter(self as *const _ as usize)?;
        super::decode_pool::profile::reject_unsupported(
            capture.is_some() || residual_capture.is_some() || !soft_tokens.is_empty()
                || deepstack.is_some() || matches!(output_head_mode, OutputHeadMode::EmbedLast),
        )?;
        if super::decode_pool::profile::selected() { self.ensure_gpu_cache_primed()?; }
        if tokens.is_empty() {
            return Err(anyhow!("forward_gpu: tokens must be non-empty"));
        }
        anyhow::ensure!(
            logits_buffer_out.is_none()
                || (matches!(output_head_mode, OutputHeadMode::All)
                    && nextn_hidden_out.is_some()),
            "forward_gpu: logits buffer capture requires OutputHeadMode::All with nextn hidden capture"
        );
        // ADR-040 Phase B4a (2026-05-23): bounds-check `slot_id` against
        // `kv_cache.n_seqs` at the public entry. Mirrors the bounds-
        // first ordering of the `MultiSeqKvCache` trait (iter-1.5
        // cfa-finding-F5).  An out-of-range slot is a caller bug, not
        // a capability error — fail fast with a clear diagnostic that
        // names the slot + the max slots configured at cache
        // construction.  Pinned by
        // `b4a_forward_gpu_slot_out_of_range_errors`.
        if slot_id.0 >= kv_cache.n_seqs {
            return Err(anyhow!(
                "forward_gpu: slot_id={} out of range (kv_cache.n_seqs={}). \
                 ADR-040 Phase B4a contract: `forward_gpu(.., slot_id)` \
                 requires `slot_id.0 < kv_cache.n_seqs`. Re-allocate the \
                 HybridKvCache with a larger `n_seqs` or pass a valid slot.",
                slot_id.0,
                kv_cache.n_seqs,
            ));
        }
        // ADR-040 Phase B4a-cont (2026-05-23): slot N > 0 SHIPPED.
        // The five kernel-dispatch sites in `gpu_full_attn.rs` now
        // accept a per-slot byte offset via `MlxBuffer::slice_view`
        // (see ADR-040 §6.1.5 closure block).  CPU cursor reads /
        // writes inside `build_gated_attn_layer` + the SDPA
        // dispatchers route through `current_len[slot_id.0]`.
        //
        // Slot 0 remains byte-identical to pre-B4a-cont (slice_view
        // at byte_offset=0 is a no-op on the kernel side); slot N>0
        // routes its K/V writes / reads to the per-slot region of
        // the full-attn cache backing `[n_seqs, n_kv_heads,
        // max_seq_len, head_dim]` F32 (per kv_cache.rs:2231-2236).
        //
        // Later phases extended the same slot identity through linear-attn,
        // spec-decode/dflash, Gemma 4, and TQ packed/norm KV paths. The owning
        // buffers keep `[n_seqs, ...]` layout while each dispatch receives a
        // zero-copy view of exactly one outer-sequence region.
        // 2026-05-03 — top-of-call pool reset. Mirrors `forward_gpu_greedy`'s
        // line-3150 call (which only fires on the greedy temp=0 fast-path).
        // Without this, every `forward_gpu_last_logits` call (sampling-mode
        // decode + the soft-token / deepstack variants + the prefill-with-
        // capture variants) grows the thread-local `DECODE_POOL`'s `in_use`
        // list monotonically. Each fresh-allocation branch in
        // `MlxBufferPool::alloc_inner` calls `register_residency_allocation`
        // → Apple's `-[IOGPUMetalResidencySet addAllocation:]`. After ~960k
        // un-recycled allocations Apple aborts (SIGABRT exit 134, six macOS
        // DiagnosticReports captured 2026-05-02 22:30 → 2026-05-03 07:15;
        // HF2Q_PROFILE_RESIDENCY_ABORT instrumentation in mlx-native at
        // commit-of-this-diff confirms the leak: 962591 fresh allocs with
        // dup=false on every line, no host-pointer reuse).
        //
        // Resetting here is safe for prefill: the prefill path also calls
        // `reset_for_prefill_chunk` at end of each K-batch layer iteration
        // (forward_gpu.rs:3008) which is bytewise-identical to this reset
        // (decode_pool.rs:137-139). Calling reset twice is a no-op the
        // second time. Resetting here is safe for decode: every per-token
        // pool-allocated `MlxBuffer` is locally bound inside this function's
        // call tree and out-of-scope by the time we return, so the next
        // call's reset moves them all to the free list as expected.
        // Previous forward has returned: pooled temporaries have no future
        // accesses; durable nextn parents/rings are direct, not pool-issued.
        super::decode_pool::checked_reset_decode_pool()?;
        let seq_len = tokens.len() as u32;
        // Joint prefill ([`super::prefill_joint`]): this forward carries the
        // chunks of one or more slots, each cut into the segments its own
        // forwards would run (the cue fold is one lane with a boundary).
        let joint = super::prefill_joint::take_request(seq_len, kv_cache.n_seqs)?;
        let required_backing = if let Some(plan) = joint.as_ref() {
            plan.lanes.iter().try_fold(0usize, |required, lane| {
                Ok::<_, anyhow::Error>(required.max(kv_cache.fa_append_requirement(
                    lane.slot, lane.rows as usize, false,
                )?))
            })?
        } else {
            kv_cache.fa_append_requirement(slot_id, tokens.len(), false)?
        };
        if joint.is_some() {
            ensure!(
                matches!(output_head_mode, OutputHeadMode::Last)
                    && soft_tokens.is_empty()
                    && deepstack.is_none()
                    && residual_capture.is_none()
                    && nextn_hidden_out.is_none()
                    && !kv_cache.la_capture_active()
                    && !super::dump_bisect::is_enabled()
                    && !super::execution_dispatch::dense_q_split_profile_enabled(),
                "a joint prefill serves the plain and the DFlash-capture prompt prefill only"
            );
        }
        // ---- ADR-019 Phase 2 iter91 Worker B (H2 production CB-count probe) ----
        //
        // When `HF2Q_DUMP_CB_COUNT=1` is set, capture the process-global
        // `mlx_native::cmd_buf_count()` atomic at the top of this prefill (after
        // the decode-pool reset to exclude any pre-prefill housekeeping CBs)
        // and emit a single `hf2q::cb_count: forward_gpu_impl pre=N post=M
        // delta=D` line to stderr immediately before `Ok(logits)` returns.
        //
        // Gated to a no-op at default (env var unset) — zero behavior change.
        // The DELTA is the AC-2 H2 signal: env=0 baseline vs env=1 sessioned
        // chain. PASS criterion (spec §7 AC-2): delta_env1 / delta_env0 ≤ 0.70
        // (≥30% reduction in CB allocations for the same fixture).
        let dump_cb_count = std::env::var("HF2Q_DUMP_CB_COUNT").ok().as_deref() == Some("1");
        let cb_count_pre = if dump_cb_count {
            mlx_native::cmd_buf_count()
        } else {
            0
        };
        let expected_pos_len = 4 * seq_len as usize;
        if positions_flat.len() != expected_pos_len {
            return Err(anyhow!(
                "forward_gpu: positions_flat.len() = {} != 4 * seq_len = {}",
                positions_flat.len(),
                expected_pos_len
            ));
        }

        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;

        // ---- Wedge-4c.5: validate DeepstackInjection up-front -------------
        //
        // Pre-flight every chunk's storage size + every position's
        // bound BEFORE starting the (expensive) GPU forward. Mirrors
        // the embed_tokens_gpu_with_soft_tokens validation pattern:
        // any deepstack misconfiguration must surface in <1ms instead
        // of producing garbage after N layers.
        if let Some(ds) = deepstack {
            let n_image = ds.image_token_positions.len();
            let n_ds_layers = ds.chunks.len();
            // n_deepstack must not exceed the LM layer count.
            if n_ds_layers > self.layers.len() {
                return Err(anyhow!(
                    "forward_gpu: deepstack n_deepstack={} > num_hidden_layers={}",
                    n_ds_layers,
                    self.layers.len()
                ));
            }
            for &p in &ds.image_token_positions {
                if (p as usize) >= tokens.len() {
                    return Err(anyhow!(
                        "forward_gpu: deepstack image_token_position {} >= tokens.len()={}",
                        p,
                        tokens.len()
                    ));
                }
            }
            // Every chunk must carry n_image_tokens * hidden F32 bytes.
            let chunk_bytes_required = n_image.saturating_mul(h as usize).saturating_mul(4);
            for (i, c) in ds.chunks.iter().enumerate() {
                let span = c.byte_len().saturating_sub(c.byte_offset() as usize);
                if span < chunk_bytes_required {
                    return Err(anyhow!(
                        "forward_gpu: deepstack chunks[{}].byte_len-offset={} < required {} \
                         (n_image_tokens={} * hidden={} * 4)",
                        i,
                        span,
                        chunk_bytes_required,
                        n_image,
                        h
                    ));
                }
            }
        }

        // ---- Acquire GPU device + kernel registry + per-layer weights ----
        //
        // Large native GGUF weights are expensive to upload to the Metal heap.
        // The pre-existing `ensure_gpu_cache_primed` method uploads their
        // recorded representations, registers the prefill kernels, and caches
        // everything in a per-thread `GPU_CACHE` keyed by `self` pointer.
        // Calling it here is idempotent: first-call from a non-warmed path still
        // works, repeat calls are O(1).
        //
        // ADR-013 P19 H12 (2026-05-01): `cmd_generate_qwen35` now invokes
        // `ensure_gpu_cache_primed` AFTER `Qwen35Model::load_from_gguf` but
        // BEFORE `prefill_start = Instant::now()`, so the one-shot upload no
        // longer pollutes the prefill timer. Compute is unchanged; only the
        // timer span moves so prompt-evaluation timing excludes model
        // materialization. Verified by a three-repetition cold bench.
        self.ensure_gpu_cache_primed()?;
        let _prepared_scratch = GPU_CACHE.with(|cell| -> Result<_> {
            let guard = cell.borrow();
            let cache = guard.as_ref().context("prepared scratch GPU cache not primed")?;
            ensure!(gpu_cache_matches_model(cache, self), "prepared scratch GPU cache model mismatch");
            cache.prepared_scratch.enter(&cache.device)
        })?;

        // ---- Upload positions buffer ----
        // Positions change every call (new token index) so they cannot be cached.
        let (pos_buf, layer_weights_gpu, device_ref, registry_ref, output_head_ref) = {
            // SAFETY: we borrow the cache immutably after ensuring it's populated.
            // We extract raw pointers to avoid lifetime issues with the RefCell borrow
            // extending across the long function body.  The cache is only invalidated
            // above (at the start of this function), never during a call.
            GPU_CACHE.with(|cell| -> Result<_> {
                let cache = cell.borrow();
                let c = cache.as_ref().unwrap();
                let pos_buf = {
                    let byte_len = positions_flat.len() * 4;
                    let mut buf = c
                        .device
                        .alloc_buffer(byte_len, DType::I32, vec![positions_flat.len()])
                        .map_err(|e| anyhow!("alloc positions: {e}"))?;
                    buf.as_mut_slice::<i32>()
                        .map_err(|e| anyhow!("positions mut_slice: {e}"))?
                        .copy_from_slice(positions_flat);
                    buf
                };
                // Return raw pointers; the cache borrow is dropped here.
                // Callers must not trigger cache invalidation while using these pointers.
                let device_ptr = &c.device as *const MlxDevice;
                let registry_ptr = &c.registry as *const KernelRegistry as *mut KernelRegistry;
                let weights_ptr = &c.layer_weights as *const Vec<LayerWeightsGpu>;
                let head_ptr = &c.output_head as *const OutputHeadGpu;
                Ok((pos_buf, weights_ptr, device_ptr, registry_ptr, head_ptr))
            })?
        };
        // SAFETY: cache is populated above and not modified below.
        let device = unsafe { &*device_ref };
        kv_cache.bind_fa_producer(device)?;
        kv_cache.ensure_fa_backing(required_backing)?;
        let mut registry = unsafe { &mut *registry_ref };
        let layer_weights_gpu = unsafe { &*layer_weights_gpu };
        let output_head = unsafe { &*output_head_ref };

        // ---- Step 1: embedding lookup → hidden ----
        //
        // ADR-005 Phase 4 Wedge-4a (2026-05-01): when `soft_tokens` is
        // non-empty, route through `embed_tokens_gpu_with_soft_tokens`
        // so positions in any soft-token range are populated from the
        // override `MlxBuffer` instead of the embedding table.  Empty
        // slice → byte-identical to the standard `embed_tokens_gpu`
        // path (text-only requests pay zero overhead — the empty-slice
        // branch is a single `is_empty()` check).
        let mut hidden = if soft_tokens.is_empty() {
            embed_tokens_gpu(
                tokens,
                &self.token_embd,
                self.token_embd_native.as_ref(),
                cfg.vocab_size,
                h,
                &device,
                &mut registry,
            )
            .context("embed_tokens_gpu")?
        } else {
            embed_tokens_gpu_with_soft_tokens(
                tokens,
                &self.token_embd,
                self.token_embd_native.as_ref(),
                cfg.vocab_size,
                h,
                soft_tokens,
                &device,
                &mut registry,
            )
            .context("embed_tokens_gpu_with_soft_tokens")?
        };

        if dump_layer_n().is_some() {
            dump_hidden_stats("embed", &hidden, seq_len, h);
        }
        if let Some(ref prefix) = dump_layer_activations_prefix() {
            dump_embed_bin(prefix, &hidden, seq_len, h);
        }

        // ADR-015 iter61a-3: per-op bisection dump (HF2Q_DUMP_LAYER env gate).
        // Whole-buffer dump (not just last-token) so two cold-process runs can
        // be byte-diffed to find the earliest divergence.  Zero-cost when env
        // unset.
        let bisect_step = if super::dump_bisect::is_enabled() {
            super::dump_bisect::next_step()
        } else {
            0
        };
        super::dump_bisect::dump(
            bisect_step,
            None,
            "embed",
            &hidden,
            &[seq_len as usize, h as usize],
            &device,
        );

        // ---- ADR-013 P21 S1: FaPrefillArena allocation ----
        //
        // Allocated ONCE per prefill (seq_len > 1), sized for the actual prompt
        // length and the FA shape (n_heads, n_kv_heads, head_dim). Reused across
        // all FullAttn layers in the loop below.
        //
        // Lifetime: dropped at end of forward_gpu_impl, AFTER the final
        // output-head commit_and_wait_labeled — which guarantees all arena
        // buffers are still alive when any CB that references them executes.
        //
        // Skip when seq_len == 1 (decode): decode never enters the FA prefill
        // bridge or the prefill branches of ops1-4 / ops6-7 commits. All decode
        // paths already use commit_labeled (no wait).
        //
        // Skip when the model has no FullAttn layers: defensive — avoids a zero-
        // useful arena allocation when running DN-only models.
        // A joint forward builds each full-attention layer per segment, on
        // the segment scratch below, and has no use for chunk-sized scratch.
        let mut fa_arena: Option<super::FaPrefillArena> = if seq_len > 1
            && joint.is_none()
            && layer_weights_gpu
                .iter()
                .any(|l| matches!(l, LayerWeightsGpu::FullAttn { .. }))
        {
            let shape = FullAttnShape::from_config(cfg);
            Some(
                super::FaPrefillArena::new(
                    &device,
                    seq_len,
                    shape.n_head,
                    shape.n_kv,
                    shape.head_dim,
                )
                .context("alloc FaPrefillArena")?,
            )
        } else {
            None
        };

        // ---- ADR-015 iter86: FaProjectionsArena allocation ----
        //
        // Allocated ONCE per prefill (seq_len > 1) when the model has at least
        // one FullAttn layer, sized for the actual prompt length and FA shape
        // (hidden_size, n_head, n_kv, head_dim, rms_norm_eps). Reused across
        // all FullAttn layers in the loop below.
        //
        // Memory footprint at apex 35B-A3B q4_0-flat pp4127 (h=2048, n_head=16,
        // n_kv=2, head_dim=256): ~405 MB. Lives for the entire prefill duration;
        // M5 Max 128 GB unified memory keeps this well within budget.
        //
        // Lifetime: dropped at end of forward_gpu_impl, AFTER the final
        // output-head commit_and_wait_labeled — which guarantees all arena
        // buffers are still alive when any CB that references them executes.
        // Same iter58b residency-rescission protection contract as
        // FaPrefillArena / DenseFfnArena / MoeFfnArena / DnPrefillArena /
        // ChunkAllocsArena.
        //
        // Skip when seq_len == 1 (decode): decode never enters the FA prefill
        // bridge or the prefill branches of ops1-4 / ops6-7 commits.
        //
        // Skip when the model has no FullAttn layers: defensive — avoids a
        // zero-useful arena allocation when running DN-only models.
        let mut fa_proj_arena: Option<super::FaProjectionsArena> = if seq_len > 1
            && joint.is_none()
            && layer_weights_gpu
                .iter()
                .any(|l| matches!(l, LayerWeightsGpu::FullAttn { .. }))
        {
            let shape = FullAttnShape::from_config(cfg);
            Some(
                super::FaProjectionsArena::new(
                    &device,
                    seq_len,
                    shape.hidden_size,
                    shape.n_head,
                    shape.n_kv,
                    shape.head_dim,
                    shape.rms_norm_eps,
                )
                .context("alloc FaProjectionsArena")?,
            )
        } else {
            None
        };

        // ---- ADR-015 iter72: DenseFfnArena allocation ----
        //
        // Allocated ONCE per prefill (seq_len > 1), sized for the actual prompt
        // length and dense FFN shape (hidden_size, intermediate_size). Reused
        // across all dense layers in the loop below.
        //
        // Lifetime: dropped at end of forward_gpu_impl, AFTER the final
        // output-head commit_and_wait_labeled — which guarantees all arena
        // buffers are still alive when any CB that references them executes.
        //
        // Skip when seq_len == 1 (decode): existing thread-local
        // `decode_pool::pooled_alloc_buffer` path is already optimal at
        // single-token granularity.
        //
        // Skip when the model has no dense FFN intermediate_size (pure-MoE
        // configs): no work for this arena.
        //
        // Memory footprint at 27B q4_0-flat pp4096 (h=5120, m=17408):
        //   3 × (4096 × 17408 × 4 bytes) ≈ 855 MB + 4 bytes silu_params.
        // Allocated once, lives for the entire prefill duration; on M5 Max
        // 128 GB unified memory this is well within budget.
        let mut dense_ffn_arena: Option<super::DenseFfnArena> = if seq_len > 1 {
            if let Some(m) = cfg.intermediate_size {
                Some(
                    super::DenseFfnArena::new(&device, seq_len, h, m)
                        .context("alloc DenseFfnArena")?,
                )
            } else {
                None
            }
        } else {
            None
        };

        // ---- ADR-015 iter72: MoeFfnArena allocation ----
        //
        // Allocated ONCE per prefill (seq_len > 1), sized for the actual
        // prompt length and MoE FFN shape. Reused across all MoE layers in
        // the loop below. Same lifetime contract + iter58b residency-
        // rescission protection as DenseFfnArena above.
        //
        // Skip when no MoE config present (pure-dense models).
        //
        // Memory footprint at 35B-A3B q4_0-flat pp4096 (h=5120, topk=8,
        // m_moe=512, m_sh=512): ~870 MB. Allocated once for the prefill;
        // M5 Max 128 GB unified memory keeps this well within budget.
        let mut moe_ffn_arena: Option<super::MoeFfnArena> = if seq_len > 1 && joint.is_none() {
            if let Some(moe) = cfg.moe.as_ref() {
                Some(
                    super::MoeFfnArena::new(
                        &device,
                        seq_len,
                        h,
                        moe.num_experts_per_tok,
                        moe.moe_intermediate_size,
                        moe.shared_expert_intermediate_size,
                        moe.num_experts,
                    )
                    .context("alloc MoeFfnArena")?,
                )
            } else {
                None
            }
        } else {
            None
        };

        // ---- ADR-015 iter74: DnPrefillArena allocation ----
        //
        // Allocated ONCE per prefill (seq_len > 1), sized for the actual
        // prompt length and DN shape (hidden_size, n_k_heads, n_v_heads,
        // d_k, d_v). Reused across all DN (LinearAttn) layers in the loop
        // below. Same lifetime contract + iter58b residency-rescission
        // protection as DenseFfnArena / MoeFfnArena above.
        //
        // Skip when seq_len == 1 (decode): existing thread-local
        // `decode_pool::pooled_alloc_buffer` path is already optimal at
        // single-token granularity, and `build_delta_net_layer_decode_into`
        // (single-CB greedy) is a different code path that this arena does
        // not target.
        //
        // Skip when the model has no LinearAttn (DN) layers: defensive.
        //
        // Memory footprint at apex 35B-A3B q4_0-flat pp4096 with the
        // typical DN shape (h, n_k_heads, n_v_heads, d_k, d_v) drawn from
        // the GGUF config — sums to a few hundred MB across the 23 slots,
        // well within M5 Max 128 GB unified memory.
        // Capture-aware arena wiring keeps short recovery/speculative
        // prefills on the same session-aware GPU path as ordinary prefill.
        let mut dn_prefill_arena: Option<super::DnPrefillArena> = if seq_len > 1
            && layer_weights_gpu
                .iter()
                .any(|l| matches!(l, LayerWeightsGpu::LinearAttn { .. }))
        {
            let dn_shape = DeltaNetLayerShape::from_config(cfg);
            Some(
                super::DnPrefillArena::new(
                    &device,
                    seq_len,
                    dn_shape.hidden_size,
                    dn_shape.n_k_heads,
                    dn_shape.n_v_heads,
                    dn_shape.d_k,
                    dn_shape.d_v,
                )
                .context("alloc DnPrefillArena")?,
            )
        } else {
            None
        };

        // ---- Joint prefill: per-segment scratch ----
        //
        // Every segment of every lane runs its row-mixing layers as its own
        // forward would: full attention and the MoE FFN on scratch sized for
        // the segment, DeltaNet with the states and the parameter blocks of
        // its own dispatches. A segment whose rows are not contiguous in the
        // forward (a shared prefix, then the lane's own rows) is built on a
        // gathered copy of its rows.
        let joint_segments: Vec<super::prefill_joint::Segment> = joint
            .as_ref()
            .map(|plan| plan.segments())
            .unwrap_or_default();
        let joint_shared_rows = joint.as_ref().map_or(0, |plan| plan.shared_rows);
        let mut joint_dn: Option<super::prefill_joint::DnRunScratch> = None;
        // MoE FFN scratch of the one call that serves every row-exact
        // segment of the forward (see the layer loop).
        let mut joint_moe_all: Option<super::MoeFfnArena> = None;
        ensure!(
            joint.is_none()
                || layer_weights_gpu.iter().all(|layer| {
                    matches!(
                        layer,
                        LayerWeightsGpu::FullAttn {
                            ffn: FfnWeightsGpu::DenseQ(_) | FfnWeightsGpu::MoeQ(_),
                            ..
                        } | LayerWeightsGpu::LinearAttn {
                            ffn: FfnWeightsGpu::DenseQ(_) | FfnWeightsGpu::MoeQ(_),
                            ..
                        }
                    )
                }),
            "a joint prefill needs quantized FFN layers"
        );
        if let Some(plan) = joint.as_ref() {
            let has_full = layer_weights_gpu
                .iter()
                .any(|l| matches!(l, LayerWeightsGpu::FullAttn { .. }));
            let has_linear = layer_weights_gpu
                .iter()
                .any(|l| matches!(l, LayerWeightsGpu::LinearAttn { .. }));
            // One set of large attention roots. Segment views retain tight
            // shapes and immutable parameters; their GPU uses are queue-ordered.
            let shared_fa = if has_full {
                let shape = FullAttnShape::from_config(cfg);
                let rows = joint_segments
                    .iter()
                    .map(|segment| segment.rows)
                    .max()
                    .context("joint prefill has no attention segments")?;
                let mut arena = super::FaPrefillArena::new(
                    &device, rows, shape.n_head, shape.n_kv, shape.head_dim,
                )?;
                let output_shape = vec![rows as usize, shape.n_head as usize, shape.head_dim as usize];
                let output_bytes = output_shape.iter().try_fold(4usize, |bytes, &extent| {
                    bytes.checked_mul(extent)
                }).context("joint attention output size overflow")?;
                arena.shared_output = Some(
                    device.alloc_buffer(output_bytes, DType::F32, output_shape)
                        .context("alloc shared joint attention output")?,
                );
                if shape.head_dim == 256
                    && super::resume_attn_fast::resume_attn_fast_enabled()
                {
                    let mut history = 0;
                    for lane in &plan.lanes {
                        let content_rows = lane
                            .boundary
                            .as_ref()
                            .map_or(lane.rows, |boundary| boundary.prefix_rows);
                        if content_rows <= super::prefill_fold::MAX_CUE_ROWS as u32 {
                            continue;
                        }
                        for slot in &kv_cache.full_attn {
                            let cursor = *slot
                                .current_len
                                .get(lane.slot.0 as usize)
                                .context("joint prefill attention slot is missing")?;
                            if slot.k.is_none() && slot.tq.is_some() {
                                let attended = cursor
                                    .checked_add(content_rows)
                                    .context("joint TQ attention length overflow")?;
                                ensure!(
                                    attended <= kv_cache.max_seq_len,
                                    "joint TQ attention exceeds cache capacity"
                                );
                                history = history.max(attended);
                            }
                        }
                    }
                    if history > 0 {
                        let history_buffers = (history <= rows)
                            .then_some((&arena.k_bf16_hm, &arena.v_bf16_hm));
                        arena.shared_resume =
                            Some(super::resume_attn_fast::ResumeTqWorkspace::new(
                                &device, rows, history, shape.n_head, shape.n_kv, shape.head_dim,
                                arena.shared_output.as_ref(),
                                history_buffers,
                            )?);
                    }
                }
                Some((
                    arena,
                    super::FaProjectionsArena::new(
                        &device, rows, shape.hidden_size, shape.n_head, shape.n_kv,
                        shape.head_dim, shape.rms_norm_eps,
                    )?,
                ))
            } else {
                None
            };
            for segment in &joint_segments {
                let fa = if let Some((arena, projections)) = shared_fa.as_ref() {
                    Some((
                        arena.shared_rows(segment.rows)?,
                        projections.shared_rows(&device, segment.rows)?,
                        super::prefill_joint::segment_positions(
                            &device,
                            positions_flat,
                            seq_len,
                            &segment.runs,
                        )?,
                    ))
                } else {
                    None
                };
                let moe = match cfg.moe.as_ref() {
                    Some(moe) if !segment.moe_row_exact() => {
                        ensure!(
                            segment.runs.len() == 1,
                            "joint prefill: a segment of {} rows behind a shared prefix",
                            segment.rows
                        );
                        Some(
                            super::MoeFfnArena::new(
                                &device,
                                segment.rows,
                                h,
                                moe.num_experts_per_tok,
                                moe.moe_intermediate_size,
                                moe.shared_expert_intermediate_size,
                                moe.num_experts,
                            )
                            .context("alloc joint prefill MoeFfnArena")?,
                        )
                    }
                    _ => None,
                };
                let mut gather = Vec::new();
                if segment.runs.len() > 1 {
                    gather.push(super::prefill_joint::rows_scratch(
                        &device,
                        segment.rows,
                        h as usize,
                    )?);
                }
                joint_scratch.push(JointSegmentScratch { fa, moe, gather });
            }
            if let Some(moe) = cfg.moe.as_ref() {
                if joint_segments.iter().any(|segment| segment.moe_row_exact()) {
                    joint_moe_all = Some(
                        super::MoeFfnArena::new(
                            &device,
                            seq_len,
                            h,
                            moe.num_experts_per_tok,
                            moe.moe_intermediate_size,
                            moe.shared_expert_intermediate_size,
                            moe.num_experts,
                        )
                        .context("alloc joint prefill forward-wide MoeFfnArena")?,
                    );
                }
            }
            if has_linear {
                let dn_shape = DeltaNetLayerShape::from_config(cfg);
                joint_dn = Some(super::prefill_joint::DnRunScratch::new(
                    &device,
                    plan,
                    super::prefill_joint::DnDims {
                        n_k_heads: dn_shape.n_k_heads,
                        n_v_heads: dn_shape.n_v_heads,
                        d_k: dn_shape.d_k,
                        d_v: dn_shape.d_v,
                        k_width: dn_shape.conv_kernel,
                        n_seqs: super::gpu_delta_net::FORWARD_DISPATCH_N_SEQS,
                    },
                )?);
            }
        }

        // ---- ADR-019 Phase 2: FFN-output ring buffers (race closure) ----
        //
        // Two-slot rings rotate by `layer_idx % 2` to hold the per-layer
        // FFN final output (`down_out` / `sum_buf` for Dense; `out_buf`
        // for MoE).  iter91 falsified the borrowed-session retain
        // hypothesis: at `MLX_UNRETAINED_REFS=1` the per-layer
        // `device.alloc_buffer` for these outputs dropped on
        // `hidden = ffn_out` reassignment (forward_gpu.rs:3382) while the
        // PRIOR layer's CB was still in flight; the residency-set
        // `removeAllocation:` fired and the GPU completed that CB with
        // `MTLCommandBufferStatus::Error`.
        //
        // The ring's persistent ARC retain across the whole prefill
        // structurally prevents the drop. Both rings are sized
        // [seq_capacity, hidden_size] F32 × 2 slots = 167 MB at apex
        // pp4096 × h=5120; both rings active simultaneously costs ~334 MB.
        //
        // Decode (`seq_len == 1`) keeps the existing per-call
        // `device.alloc_buffer` shape (decode never engages the
        // multi-layer race surface — each token is its own GPU sync).
        let encoder_session_enabled = LayerEncoder::env_enabled() && seq_len > 1;
        let small_nextn_verifier = seq_len > 1
            && seq_len <= 8
            && matches!(output_head_mode, OutputHeadMode::All)
            && nextn_hidden_out.is_some();
        let configured_ffn_terminal_k_batch = std::env::var("HF2Q_FFN_TERMINAL_K_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&k| k >= 1)
            .unwrap_or(8);
        // `HF2Q_QWEN_PREFILL_WAIT_LAYERS` above 1: a text prompt-prefill
        // forward submits each layer's command buffer as soon as it is
        // encoded (`pipelined_layers` below), so the GPU runs it while the
        // host encodes the next layer, and the host waits once per that many
        // layers (a forward of at most 32 rows keeps its cadence of
        // `HF2Q_FFN_TERMINAL_K_BATCH` layers). Forwards with a host-side
        // reader or writer beyond the captured layers keep their waits.
        let configured_wait_layers = if seq_len > 1
            && soft_tokens.is_empty()
            && deepstack.is_none()
            && residual_capture.is_none()
            && !kv_cache.la_capture_active()
            && !super::dump_bisect::is_enabled()
            && dump_layer_n().is_none()
            && dump_layer_activations_prefix().is_none()
            && !super::execution_dispatch::dense_q_split_profile_enabled()
        {
            super::prefill_prepared::wait_layers()
        } else {
            1
        };
        // The growth-limited pool profile has its own quota and no release:
        // a forward keeps its waits there.
        // Without the scratch reset at a layer's host wait nothing bounds
        // what skipped waits accumulate: such a forward keeps its waits too.
        // And only where a layer's scratch is bounded, in the prepared
        // scope. A route switch that takes a forward off it (a dump, a profile)
        // leaves the forward its waits.
        let pipelined_layers = configured_wait_layers > 1
            && super::decode_pool::default_pool()
            && layer_scratch_resets()
            && super::prefill_prepared::route_in_scope()
            && {
                let routes = self.unfolded_routes();
                !routes.any()
                    && if joint.is_some() {
                        prefill_layers_prepared(layer_weights_gpu, cfg, routes)
                    } else {
                        prefill_scratch_bounded(layer_weights_gpu, cfg)
                    }
            };
        // A joint forward, and a forward that skips host waits, pool more
        // scratch than a single slot's forward that waits at every layer.
        // From here to the reset after this forward the pool is capped:
        // checked before every pooled allocation, and its free buffers are
        // released at a reset when they exceed the retained cap.
        super::decode_pool::cap_pool(
            (pipelined_layers || !joint_segments.is_empty())
                .then(super::prefill_prepared::prefill_pool_caps),
        );
        // The scratch one layer of this forward may request, where the bound
        // is derived: the prepared route.
        let layer_scratch_bound = (seq_len > 1 && super::prefill_prepared::route_in_scope()).then(|| {
            let mut slots: Vec<u32> = joint_segments.iter().map(|segment| segment.slot.0).collect();
            slots.sort_unstable();
            slots.dedup();
            super::prefill_prepared::prefill_layer_scratch_bound_bytes(
                cfg,
                seq_len as usize,
                slots.len().max(1),
                joint.is_some()
                    && cfg.head_dim == 256
                    && super::resume_attn_fast::resume_attn_fast_enabled()
                    && kv_cache.full_attn.iter().all(|slot| slot.k.is_none() && slot.tq.is_some()),
            )
        });
        let prefill_wait_layers = if seq_len > 32 {
            configured_wait_layers
        } else {
            configured_ffn_terminal_k_batch
        };
        // One command buffer per layer: the layer builders carry their
        // stages into the session's open command buffer, which the FFN
        // terminal then submits.
        let _single_command_layers = super::prefill_prepared::SingleCommandLayers::set(
            pipelined_layers && encoder_session_enabled,
        );
        // Such a forward's layer submits skip the shared-event fence and
        // hand their command buffers to the forward's kept list
        // (`encoder_stage::SubmittedCommands`, opened by `forward_gpu_impl`).
        super::encoder_stage::set_pipelined(pipelined_layers);
        let ffn_terminal_k_batch = if small_nextn_verifier {
            // Exact speculative verification is a fixed, short graph whose
            // scratch buffers are retained until the output-head drain. One
            // terminal layer boundary avoids seven redundant waits on Qwen3.8
            // while preserving dispatch order and arithmetic.
            layer_weights_gpu.len().max(1)
        } else if pipelined_layers {
            prefill_wait_layers
        } else {
            effective_ffn_terminal_k_batch(seq_len, configured_ffn_terminal_k_batch)
        };

        let mut dense_ffn_output_ring: Option<super::DenseFfnOutputRingBuffer> =
            if seq_len > 1 && cfg.intermediate_size.is_some() {
                Some(
                    super::DenseFfnOutputRingBuffer::new(&device, seq_len, h)
                        .context("alloc DenseFfnOutputRingBuffer")?,
                )
            } else {
                None
            };
        let mut moe_ffn_output_ring: Option<super::MoeFfnOutputRingBuffer> =
            if seq_len > 1 && cfg.moe.is_some() {
                Some(
                    super::MoeFfnOutputRingBuffer::new(&device, seq_len, h)
                        .context("alloc MoeFfnOutputRingBuffer")?,
                )
            } else {
                None
            };

        // ---- ADR-019 Phase 2 iter90b H4b: LayerBoundaryArena allocation ----
        //
        // Lifts the per-layer `device.alloc_buffer` calls for `ffn_input_buf`
        // and `ffn_residual_buf` (formerly at the start of each layer's FFN
        // block) to a per-prefill arena.  Closes Codex finding #2 against
        // iter90: those two `MlxBuffer`s are bound into the FFN encoder and
        // their per-layer drop CAN trigger the iter58b residency-rescission
        // failure mode under `MLX_UNRETAINED_REFS=1`.
        //
        // Allocated ONCE per prefill (`seq_len > 1`); reused across all N
        // layers (content overwritten each layer by
        // `dispatch_fused_residual_norm_f32`).  Decode (seq_len == 1) keeps
        // the per-call alloc shape (DROP_SITE per iter90b spec §1.1, §5.2).
        //
        // Memory cost: 2 × seq_len × hidden_size × 4 bytes = 167 MB at
        // pp4096 × h=5120 (Qwen3.6 27B/35B). Negligible vs the existing
        // ~870 MB MoeFfnArena footprint on apex.
        let layer_boundary_arena: Option<super::LayerBoundaryArena> = if seq_len > 1 {
            Some(
                super::LayerBoundaryArena::new(&device, seq_len, h)
                    .context("alloc LayerBoundaryArena")?,
            )
        } else {
            None
        };

        // ---- ADR-019 Phase 2 iter91: borrowed-`&mut EncoderSession`
        //      multi-stage chain (the H2 CB-count reduction primitive,
        //      proven by /opt/mlx-native/tests/encoder_session_cb_count_smoke.rs
        //      at factor-2x reduction).
        //
        // Construct the session ONCE per `forward_gpu_impl` call (one
        // allocation, one drop), gated on `seq_len > 1` (decode goes
        // through the per-token `forward_gpu_greedy` which never engages
        // the multi-layer chain) AND `LayerEncoder::env_enabled()`
        // (HF2Q_ENCODER_SESSION=1).  The borrow is threaded through the
        // per-layer loop below via `layer_session.as_mut()` /
        // `as_deref_mut()` to:
        //   1. The inline FFN encoder construction (the `enc fused_res_norm`
        //      site below) where `LayerEncoder::from_session_or_plain`
        //      consumes the borrow and releases it at the FFN's terminal
        //      `commit_and_wait_labeled` (K-boundary) or
        //      `carry_into_next_stage` (intra-K).
        //   2. `build_gated_attn_layer`'s `layer_session` parameter (the
        //      ops1-4 + ops6-7 helper).
        //   3. `build_delta_net_layer_with_arena`'s `layer_session`
        //      parameter (the DN stage_a helper).
        //
        // The final transformer layer drains this session through
        // `commit_and_wait_labeled_terminal`, without allocating a discarded
        // next-stage CB. The output head owns a separate encoder under env=1,
        // so it cannot drain or reuse the layer session. Dropping a Fenced
        // session BEFORE the matching wait-event lands is the iter90b
        // "14-minute Metal back-pressure hang" antipattern that this
        // borrowed-session shape structurally avoids.
        //
        // env=0 (default): None.  Each per-layer LayerEncoder constructor
        // opens its own owned `CommandEncoder` (Plain variant) — byte-
        // identical to pre-iter91 behavior.  AC-1 regression test PASS
        // is the empirical guard.
        let mut layer_session: Option<mlx_native::EncoderSession> =
            if seq_len > 1 && super::encoder_stage::LayerEncoder::env_enabled() {
                Some(
                    device
                        .encoder_session().map(crate::inference::native_observation::optional_session)
                        .context("alloc layer_session for borrowed-session multi-stage chain")?
                        .expect(
                            "LayerEncoder::env_enabled() == true ⇒ \
                         MlxDevice::encoder_session() returns Some(_)",
                        ),
                )
            } else {
                None
            };

        // Chunk-only storage has no reader on the ordinary recurrent route.
        // Use the dispatcher's exact flag/row/head predicate before allocating
        // either caller-owned chunk arena. Eligible investigation forwards keep
        // their existing wrapper/internal arena paths and kernel arithmetic.
        let mut chunk_allocs_arena: Option<super::ChunkAllocsArena> = if
            super::gpu_delta_net::chunk_path_eligible(seq_len, cfg.linear_key_head_dim)
            && layer_weights_gpu
                .iter()
                .any(|l| matches!(l, LayerWeightsGpu::LinearAttn { .. }))
        {
            let dn_shape = DeltaNetLayerShape::from_config(cfg);
            Some(
                super::ChunkAllocsArena::new(
                    &device,
                    seq_len,
                    dn_shape.n_v_heads,
                    dn_shape.d_k,
                    dn_shape.d_v,
                )
                .context("alloc ChunkAllocsArena")?,
            )
        } else {
            None
        };

        // ---- ADR-015 iter83: ChunkInternalArena allocation ----
        //
        // Caller-owned arena for the 7 large + 5 small mlx-native-internal
        // chunk-pipeline scratches (g_cumsum, A_strict, A_inv, w, u, h,
        // v_new + 5 param buffers). Allocated ONCE per prefill, sized for
        // the actual chunk-pipeline shape (b=1, t=seq_len, hg=h=n_v_heads,
        // k=d_k, v=d_v, bt=64), reused across all DN (LinearAttn) layers.
        //
        // Workload-conditional WIN by design (mirrors iter78 ChunkAllocsArena):
        // - NEUTRAL on default pp4123 (chunk path predicate fails: pp4123 % 64 != 0).
        // - Expected -50 to -100 ms wall improvement on chunk-engaged
        //   4096-token prefill, additive to iter78's ChunkAllocsArena win.
        //
        // Only allocated when (1) the iter78 chunk_allocs_arena is allocated
        // AND (2) the apex chunk-pipeline shape constraints fit
        // (K==MAX_K=128, BT==FIXED_BT=64, t%bt==0). The ChunkInternalArena::new
        // constructor enforces these; if any constraint fails (e.g. on a
        // model with K!=128 or seq_len%64!=0), we fall back to None and the
        // chunk dispatch uses its existing per-call alloc path.
        //
        // Memory footprint at apex pp4096 with Qwen3.6 35B-A3B shape:
        // ~235 MB total. Allocated on top of iter78's ~270 MB ChunkAllocsArena.
        let mut chunk_internal_arena: Option<
            mlx_native::ops::chunk_gated_delta_rule::ChunkInternalArena,
        > = if chunk_allocs_arena.is_some() {
            let dn_shape = DeltaNetLayerShape::from_config(cfg);
            // ChunkInternalArena::new returns Err on shape constraint
            // violations (K!=128, BT!=64, t%bt!=0, H%Hg!=0). For chunk-
            // engaged prefill (seq_len % 64 == 0 enforced by the runtime
            // chunk_path_eligible predicate elsewhere) on Qwen3.6 35B-A3B
            // (K=V=128, n_k_heads%n_v_heads==0), all constraints hold and
            // we expect Ok. For models that don't fit, we silently skip
            // the internal arena (chunk dispatch falls back to per-call
            // alloc) — the iter78 arena still eliminates the wrapper
            // scratches.
            mlx_native::ops::chunk_gated_delta_rule::ChunkInternalArena::new(
                &device,
                /* b  */ 1,
                /* t  */ seq_len,
                /* hg */ dn_shape.n_v_heads,
                /* h  */ dn_shape.n_v_heads,
                /* k  */ dn_shape.d_k,
                /* v  */ dn_shape.d_v,
                /* bt */ 64,
            )
            .ok()
        } else {
            None
        };

        // ---- Step 2: per-layer forward pass ----
        let decode_profile = std::env::var("HF2Q_DECODE_PROFILE").is_ok();
        let mut total_attn_us = 0u64;
        let mut total_ffn_us = 0u64;
        let mut total_norm_us = 0u64;
        let mut total_residual_us = 0u64;
        let mut total_linear_attn_us = 0u64;
        let mut total_full_attn_us = 0u64;

        // ADR-013 P20 (2026-05-01) — K-batched FFN terminal commit.
        //
        // The per-layer FFN terminal `commit_and_wait_labeled` accounts for
        // 40 of the 161 commit_and_wait calls per Qwen3.6 35B-A3B prefill
        // (P19 H9 measurement, commit `270eaae`). Each commit costs ~1.32 ms
        // floor on M5 Max → ~52 ms wasted on per-layer sync at K=1.
        //
        // With K>1 we replace the FFN terminal `commit_and_wait_labeled` with
        // a non-waiting `commit_labeled` for layers where (layer_idx + 1) % K
        // != 0; the K-th layer in each window keeps its `commit_and_wait` so
        // host gets back its sync. Pool reset (`reset_for_prefill_chunk`) is
        // ALSO deferred to K-boundaries so pooled scratches that remain
        // GPU-referenced across the K-window are not recycled mid-flight (the
        // W-5b.14 / iter58b residency-rescission failure mode).
        //
        // SAFE DEFAULT: K=1 (env unset) is byte-identical to pre-P20 behaviour.
        // Operator opts in via `HF2Q_FFN_TERMINAL_K_BATCH=N` for N>=2. Bench
        // before promoting any K>1 to default per
        // `feedback_evidence_first_no_blind_kernel_rewrites`.
        //
        // Decode (seq_len == 1) keeps the existing `commit()` (no wait) path
        // and per-token `reset_decode_pool` — the K-batch only applies to
        // prefill (seq_len > 1).
        let n_layers = layer_weights_gpu.len();

        // ADR-019 Phase 1 — output-head + last-layer fusion eligibility.
        //
        // When eligible, the LAST layer's MoeQ/DenseQ FFN-terminal CB is
        // NOT committed at the K-boundary; instead the still-open encoder
        // is held in `last_layer_held_enc` and threaded into
        // `apply_output_head_gpu_last` after the layer loop.  The output
        // head encodes output_norm + lm_head into the same CB and issues
        // the terminal `commit_and_wait_labeled`, draining both the
        // last-layer FFN dispatches and the output-head dispatches in a
        // single GPU sync.  Drops 1 commit_and_wait per prefill (AC-P5:
        // pp80 sync_count 6 → 5).
        //
        // Eligibility criteria (Chesterton's fence preservation):
        // - prefill (seq_len > 1) — decode goes through `forward_gpu_greedy`.
        // - `OutputHeadMode::Last` only — `All` returns full per-token
        //   logits and currently has no last-row hand-off; `EmbedLast`
        //   skips lm_head entirely (separate Phase 1 follow-up).
        // - No diagnostic env active: `HF2Q_DUMP_LAYER_N` /
        //   `HF2Q_DUMP_LAYER_ACTIVATIONS` / `dump_bisect` would read
        //   `as_slice` mid-flight on the held encoder.  ADR-012 P9b
        //   `capture` and `hidden_out` likewise download `hidden` AFTER
        //   the FFN commit — fusion holds them OPEN, so we fall back.
        // - Deepstack: only injects on layers `il < n_deepstack`; the
        //   last layer is past `n_deepstack` for every Qwen3-VL config
        //   shipped to date, but we still gate per-call to be safe.
        //
        // FFN-arm gate (only MoeQ/DenseQ keep the encoder live; F32-MoE
        // and F32-Dense build their own encoder + commit internally) is
        // enforced inline at the K-boundary commit sites below.
        // ADR-019 Phase 2 iter90 OQ2 disposition: when HF2Q_ENCODER_SESSION=1,
        // disable the last-layer-held encoder optimization. Threading an
        // `EncoderSession`-backed encoder into `apply_output_head_gpu_into`'s
        // `caller_enc: Option<CommandEncoder>` parameter would force a
        // synchronous boundary at output-head (drain-via-commit_and_wait
        // before re-opening), which contradicts the wire-up's "non-blocking
        // fences" direction. Better to leave a small per-prefill perf nick
        // on the env=1 path than entangle iter90's scope. See
        // `/opt/hf2q/.cfa-archive/iter90/operator_decisions.md` OQ2.
        //
        // ADR-053: a vector for the FFN output keeps the residual out of the
        // FFN command buffer's own add; `steer_layer` adds it afterwards.
        let glp_writer_site = self.glp.as_ref().is_some_and(|glp| glp.steers_ffn_output());
        let phase1_fusion_env_eligible = seq_len > 1
            && !LayerEncoder::env_enabled()
            && matches!(output_head_mode, OutputHeadMode::Last)
            && capture.is_none()
            && hidden_out.is_none()
            && dump_layer_n().is_none()
            && dump_layer_activations_prefix().is_none()
            && !super::dump_bisect::is_enabled()
            && deepstack
                .map(|ds| n_layers > ds.chunks.len())
                .unwrap_or(true);
        let mut last_layer_held_enc: Option<mlx_native::CommandEncoder> = None;

        // ADR-019 Phase 2 iter92 — K-batch ARC hold for cross-layer
        // device-allocated buffers.
        //
        // The FA bridge (`apply_flash_attn_prefill_seq_major`) returns its
        // F32 output (`out_seq` at gpu_full_attn.rs:1413) as a per-call
        // `device.alloc_buffer` MlxBuffer.  That buffer becomes `attn_out`
        // in this loop and is bound into `dispatch_fused_residual_norm_f32`
        // via `&attn_out` (see line ~3036 below).  At end of the layer
        // iteration, `attn_out` falls out of scope and its `MlxBuffer::Drop`
        // fires `removeAllocation:` on the residency set (deferred —
        // flushed at the next CommandEncoder::commit*).  Under
        // `MLX_UNRETAINED_REFS=1` the in-flight FFN CB (intra-K, non-
        // blocking commit) loses access to its bound `attn_out` and the
        // K-boundary `commit_and_wait` reports `MTLCommandBufferStatus::
        // Error` — the iter91 H4 race.
        //
        // Fix: stash an `Arc`-clone of every `attn_out` into this Vec so
        // the underlying allocation outlives the in-flight CB.  Vec is
        // cleared at the K-boundary (after the K-boundary's
        // `commit_and_wait_labeled` drains the GPU, line ~3650 below).
        // Memory cost at apex 27B-DWQ46 (16 FA layers, K=8, attn_out =
        // seq×nh×d×4 = 4096×16×256×4 = 67 MB): worst-case 8×67MB = 536 MB
        // held during one K-batch.  Fits comfortably in 128 GB unified
        // memory.  DN's `attn_out` is pool-allocated (no residency-set
        // membership in the storage Arc) so pushing it into this Vec is
        // harmless but unnecessary — for code uniformity, both layer
        // kinds push.
        let mut attn_out_holds: Vec<MlxBuffer> =
            Vec::with_capacity(ffn_terminal_k_batch.max(1) as usize);

        // ADR-015 iter95 — K-batch hold-vec for the per-layer `hidden`
        // ARC clone.
        //
        // # Bug fixed
        //
        // iter93 final-report §"K-batch ladder under env=1+UNRETAINED"
        // localized a silent drift to the triple combo
        // `HF2Q_ENCODER_SESSION=1` + `MLX_UNRETAINED_REFS=1` + K>1.
        // iter95 forensic dump_bisect (`/opt/hf2q/.cfa-archive/iter95/`)
        // ran per-layer dumps under env=1+UNRETAINED+K=2 and observed
        // that `dump_bisect::flush_gpu`'s `sess.commit_and_wait()` FAILS
        // with a `MTLCommandBufferStatus::Error` at the FIRST dump
        // (layer 0 attn_out), which made every subsequent dump read
        // pre-write all-zeros (sha `7d43a6d0`).
        //
        // Root cause: at the per-layer-loop tail, `hidden = ffn_out`
        // REPLACES the old `hidden` Arc (= the embed buffer at layer 0
        // OR the prior layer's ring-slot clone at layer N>0).  Under
        // `MLX_UNRETAINED_REFS=1` the OPEN session CB does NOT
        // ARC-retain the bound `hidden` buffer for
        // `dispatch_fused_residual_norm_f32` (forward_gpu.rs ~3094 —
        // reads `hidden` as the residual operand) — the embed
        // allocation's last clone is the per-layer iteration `hidden`
        // local, and replacing it on the next iteration drops the Arc.
        // `MlxBufferStorage::Drop` queues `removeAllocation:` on the
        // residency set (deferred per `buffer.rs:68-77` doc comment;
        // flushed at the next `CommandEncoder::commit*`).  At env=1
        // K>1, the next commit IS the K-boundary `commit_and_wait` —
        // by which point the residency-set rescission has staged for
        // the embed allocation while it is STILL bound into the open
        // CB's encoded fused_residual_norm dispatch.  Result: GPU CB
        // error → silent drift (env=1 path absorbs error into
        // deterministic-but-wrong output).
        //
        // # Fix mechanism
        //
        // Mirror iter92's `attn_out_holds` shape: ARC-clone EVERY
        // per-layer `hidden` value into this Vec at the TOP of each
        // iteration (before the `hidden = ffn_out` reassignment that
        // would otherwise drop it).  The Vec is cleared at K-boundary
        // alongside `attn_out_holds` (line ~3776 below).  Memory cost
        // mirrors `attn_out_holds`: at 27B-dwq46 K=8, 8×(seq×h×4) =
        // 8×(4096×5120×4) = 640 MB worst case; fits comfortably in
        // 128 GB unified memory.  Skipped at decode (seq_len == 1)
        // because decode is single-token DROP_SITE per iter90b spec.
        //
        // # Scope contract
        //
        // ONLY closes the iter93 K>1 + env=1 + UNRETAINED silent drift.
        // Does NOT change env=0 / env=1+retained-refs / decode behaviour
        // — the Arc clone is sub-µs and the Vec drop on the env=0 path
        // happens at K-boundary like attn_out_holds.  Env=0 was already
        // byte-identical to baseline at all K values per iter93 K-ladder.
        let mut hidden_holds: Vec<MlxBuffer> =
            Vec::with_capacity(ffn_terminal_k_batch.max(1) as usize);

        // ADR-015 iter94 Task #3 — install layer_session as the
        // dump_bisect drainer so `flush_gpu` (called by every dump call
        // site below) routes through `session.commit_and_wait +
        // reset_for_next_stage` instead of opening a fresh CB.  Without
        // this, env=1 (HF2Q_ENCODER_SESSION=1) bisection sees stale
        // pre-write reads (iter93 Phase C found all-zero ffn_out for
        // session-only env=1).  Cleared after the layer loop below;
        // gated on `dump_bisect::is_enabled()` so the production hot
        // path (env unset) skips the install entirely.
        let dump_bisect_active = super::dump_bisect::is_enabled();
        if dump_bisect_active {
            if let Some(sess) = layer_session.as_mut() {
                super::dump_bisect::set_active_session(sess);
            }
        }

        let mut session_carry_pending = false;
        for (layer_idx, layer_gpu) in layer_weights_gpu.iter().enumerate() {
            let layer_scratch_before = super::decode_pool::issued_total();
            // The residual entering this layer, kept for the activation
            // capture at the layer tail. The layer never writes it: its
            // output goes to the other ring slot or to a fresh buffer.
            let captured_input = capture
                .as_ref()
                .is_some_and(|target| target.captures_input(layer_idx))
                .then(|| hidden.clone());
            // K-boundary: last layer in the window OR final layer overall.
            // At K=1 every layer is a boundary (= current behaviour).
            //
            // A layer the host copies at its tail (the activation capture
            // or the calibration residual capture) is a boundary too: its
            // FFN terminal must wait, or the copy reads the two-slot output
            // ring before the GPU has written this layer into it and
            // returns an earlier layer's residual stream.
            let host_reads_layer = capture.as_ref()
                .is_some_and(|target| target.is_target_layer(layer_idx))
                || residual_capture
                    .as_ref()
                    .is_some_and(|cap| cap.layer == layer_idx);
            let mut is_k_boundary = seq_len == 1
                || ffn_terminal_k_batch <= 1
                || (layer_idx + 1) % ffn_terminal_k_batch == 0
                || (layer_idx + 1) == n_layers
                || host_reads_layer;
            let layer_cpu = &self.layers[layer_idx];

            // ADR-015 iter95 — push the per-layer `hidden` ARC clone into
            // the K-batch hold-vec BEFORE the layer body uses it.  This
            // ensures the buffer's residency-set membership stays alive
            // across the full K-window even when the layer-tail
            // `hidden = ffn_out` reassignment drops the per-iteration
            // local Arc.  See `hidden_holds` decl above (~line 2671) for
            // the full root-cause analysis (iter95 forensic dump_bisect
            // pinned this to the FIRST dump under env=1+UNRETAINED+K=2).
            //
            // Skip at decode (seq_len == 1) — single-token DROP_SITE,
            // no K-window race surface.  Cleared at K-boundary alongside
            // attn_out_holds (line ~3776 below).
            if seq_len > 1 {
                hidden_holds.push(hidden.clone());
            }

            // ADR-015 iter61a-3: thread-local tag for within-layer dump call sites.
            super::dump_bisect::set_current_layer(bisect_step, layer_idx);

            // Wave 5b.8: per-layer total wall-clock — captures attn +
            // residual+norm + FFN + residual2 for the whole layer body,
            // separated by linear-attn vs full-attn slot kind so the
            // pp4096 chunk-pipeline regression can be attributed
            // (48 of 64 layers in Qwen3.6 27B are linear-attn DeltaNet).
            let _w5b8_layer_total = super::wave5b8_profile::Section::start(match layer_gpu {
                LayerWeightsGpu::LinearAttn { .. } => {
                    super::wave5b8_profile::SectionKind::LayerLinearTotal
                }
                LayerWeightsGpu::FullAttn { .. } => {
                    super::wave5b8_profile::SectionKind::LayerFullTotal
                }
            });

            // --- Attention ---
            let t_attn_start = if decode_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let attn_out = match layer_gpu {
                LayerWeightsGpu::FullAttn { attn, .. } if joint.is_some() => {
                    // Joint prefill: the layer is built once per segment,
                    // with the rows, cursor, positions, slot and scratch that
                    // segment's own forward has, and the outputs are joined.
                    let shape = FullAttnShape::from_config(cfg);
                    let full_attn_rank = match kv_cache.slot_index_for_layer(layer_idx as u32) {
                        Some(super::kv_cache::LayerSlot::Full(rank)) => rank as usize,
                        other => {
                            return Err(anyhow!(
                                "layer {layer_idx}: expected FullAttn slot, got {:?}",
                                other
                            ))
                        }
                    };
                    let max_seq = kv_cache.full_attn_capacity();
                    let width = h as usize;
                    ensure!(
                        joint_scratch.len() == joint_segments.len(),
                        "joint prefill: full-attention segment scratch is missing"
                    );
                    let joined = super::decode_pool::pooled_alloc_buffer(
                        &device,
                        seq_len as usize * width * 4,
                        DType::F32,
                        vec![seq_len as usize, width],
                    )
                    .map_err(|e| anyhow!("alloc joint prefill attention output: {e}"))?;
                    if joint_scratch.iter().any(|scratch| !scratch.gather.is_empty()) {
                        // A segment behind a shared prefix reads a private
                        // copy of the shared rows followed by its own rows.
                        let mut enc =
                            LayerEncoder::from_session_or_plain(&device, layer_session.as_mut())
                                .context("enc joint prefill attention gather")?;
                        for (segment, scratch) in joint_segments.iter().zip(joint_scratch.iter()) {
                            if let Some(rows) = scratch.gather.first() {
                                super::prefill_joint::gather_segment(
                                    enc.encoder(),
                                    &mut registry,
                                    &device,
                                    &hidden,
                                    segment,
                                    rows,
                                    h,
                                )
                                .with_context(|| {
                                    format!("joint prefill attention gather layer {layer_idx}")
                                })?;
                            }
                        }
                        enc.fence_or_commit("layer.full_attn.joint_gather")
                            .context("commit joint prefill attention gather")?;
                    }
                    let mut outputs = Vec::with_capacity(joint_segments.len());
                    for (segment, scratch) in joint_segments.iter().zip(joint_scratch.iter_mut()) {
                        let x = match scratch.gather.first() {
                            Some(rows) => rows.clone(),
                            None => super::prefill_joint::row_view(
                                &hidden,
                                segment.runs[0].first,
                                segment.rows,
                                width,
                            )
                            .with_shape(vec![segment.rows as usize, width])
                            .map_err(|e| anyhow!("joint prefill attention input rows: {e}"))?,
                        };
                        let (arena, projections, positions) = scratch
                            .fa
                            .as_mut()
                            .ok_or_else(|| anyhow!("joint prefill: full-attention scratch is missing"))?;
                        let slot = &mut kv_cache.full_attn[full_attn_rank];
                        outputs.push(
                            build_gated_attn_layer(
                                &device,
                                &mut registry,
                                &x,
                                positions,
                                attn,
                                Some(slot),
                                max_seq,
                                segment.rows,
                                shape.hidden_size,
                                shape.n_head,
                                shape.n_kv,
                                shape.head_dim,
                                shape.rotary_dim,
                                shape.rope_theta,
                                shape.mrope_section,
                                shape.rms_norm_eps,
                                Some(arena),
                                Some(projections),
                                Some(&mut attn_out_holds),
                                layer_session.as_mut(),
                                segment.slot,
                            )
                            .with_context(|| {
                                format!(
                                    "full_attn layer {layer_idx} slot {} rows {:?}",
                                    segment.slot.0, segment.runs
                                )
                            })?,
                        );
                    }
                    let mut enc =
                        LayerEncoder::from_session_or_plain(&device, layer_session.as_mut())
                            .context("enc joint prefill attention join")?;
                    for (segment, output) in joint_segments.iter().zip(&outputs) {
                        super::prefill_joint::scatter_segment(
                            enc.encoder(),
                            &mut registry,
                            &device,
                            output,
                            segment,
                            joint_shared_rows,
                            &joined,
                            h,
                        )
                        .with_context(|| format!("joint prefill attention join layer {layer_idx}"))?;
                    }
                    enc.fence_or_commit("layer.full_attn.cue_fold_join")
                        .context("commit joint prefill attention join")?;
                    joined
                }
                LayerWeightsGpu::FullAttn { attn, .. } => {
                    let shape = FullAttnShape::from_config(cfg);
                    // Resolve the persistent full-attn cache slot for this layer so
                    // decode attends to all prior tokens, not just the current step.
                    // slot_index_for_layer returns the index into kv_cache.full_attn;
                    // for FullAttention layers it returns FullAttn(rank).
                    let full_attn_rank = match kv_cache.slot_index_for_layer(layer_idx as u32) {
                        Some(super::kv_cache::LayerSlot::Full(rank)) => rank as usize,
                        other => {
                            return Err(anyhow!(
                                "layer {layer_idx}: expected FullAttn slot, got {:?}",
                                other
                            ))
                        }
                    };
                    let max_seq = kv_cache.full_attn_capacity();
                    let slot = &mut kv_cache.full_attn[full_attn_rank];
                    build_gated_attn_layer(
                        &device,
                        &mut registry,
                        &hidden,
                        &pos_buf,
                        attn,
                        Some(slot),
                        max_seq,
                        seq_len,
                        shape.hidden_size,
                        shape.n_head,
                        shape.n_kv,
                        shape.head_dim,
                        shape.rotary_dim,
                        shape.rope_theta,
                        shape.mrope_section,
                        shape.rms_norm_eps,
                        fa_arena.as_mut(),
                        fa_proj_arena.as_mut(),
                        // ADR-019 Phase 2 iter92 — pass the K-batch
                        // hold-vec so the FA helper pushes its per-call
                        // `out_seq` Arc-clone into it before the
                        // function-local binding falls out of scope.
                        // See attn_out_holds doc above (~line 2640).
                        if seq_len > 1 {
                            Some(&mut attn_out_holds)
                        } else {
                            None
                        },
                        // iter91: thread the borrowed session into the
                        // FA helper.  `as_mut()` re-borrows the
                        // `Option<EncoderSession>` for this call's
                        // lifetime; the helper releases the borrow at
                        // its terminal `fence_or_commit` so the next
                        // helper / FFN inline encoder can re-borrow.
                        layer_session.as_mut(),
                        // ADR-040 Phase B4a-cont (2026-05-23): per-
                        // slot identity routed into the FA-layer
                        // dispatcher.  `slot_id` was bounds-checked
                        // + accepted as the public-entry param in
                        // Phase B4a; B4a-cont threads it through to
                        // the kernel-dispatch sites via slice_view.
                        slot_id,
                    )
                    .with_context(|| format!("full_attn layer {layer_idx}"))?
                }
                LayerWeightsGpu::LinearAttn { attn, .. } => {
                    let shape = DeltaNetLayerShape::from_config(cfg);
                    let km1 = (cfg.linear_conv_kernel_dim.saturating_sub(1).max(1)) as usize;
                    let qkv_channels = shape.qkv_channels() as usize;
                    let rec_size = (cfg.linear_key_head_dim
                        * cfg.linear_value_head_dim
                        * cfg.linear_num_value_heads) as usize;

                    // --- Read SSM state from kv_cache (slot indexed by linear-attn rank) ---
                    // Conv state and recurrent state both use GPU ping-pong — no CPU round-trip.
                    let linear_slot_idx = match kv_cache.slot_index_for_layer(layer_idx as u32) {
                        Some(super::kv_cache::LayerSlot::Linear(rank)) => rank as usize,
                        _ => {
                            tracing::warn!(
                                "forward_gpu: no linear-attn slot for layer {layer_idx}"
                            );
                            usize::MAX
                        }
                    };

                    // Ping-pong buffers: GPU reads from `_in`, writes to `_out`.
                    // After the call, caller swaps them (O(1) pointer swap).
                    let zero_conv_in: MlxBuffer;
                    let zero_conv_out: MlxBuffer;
                    let zero_rec_buf_in: MlxBuffer;
                    let zero_rec_buf_out: MlxBuffer;
                    let (conv_in_ref, conv_out_ref, state_in_ref, state_out_ref): (
                        &MlxBuffer,
                        &MlxBuffer,
                        &MlxBuffer,
                        &MlxBuffer,
                    ) = if linear_slot_idx != usize::MAX {
                        let slot = &kv_cache.linear_attn[linear_slot_idx];
                        // ADR-040 M-QWEN: parity-aware per-slot (current,
                        // scratch) selection — the named fields are NOT
                        // necessarily "current" for this slot.
                        let (conv_cur, conv_scr) = slot.conv_bufs_for_slot(slot_id);
                        let (rec_cur, rec_scr) = slot.recurrent_bufs_for_slot(slot_id);
                        (conv_cur, conv_scr, rec_cur, rec_scr)
                    } else {
                        // Fallback: allocate throwaway scratch buffers.
                        let zero_conv_cpu = vec![0.0f32; km1 * qkv_channels];
                        let zero_rec_cpu = vec![0.0f32; rec_size];
                        zero_conv_in = upload_f32(&zero_conv_cpu, &device)
                            .context("alloc zero conv state_in")?;
                        zero_conv_out = upload_f32(&zero_conv_cpu, &device)
                            .context("alloc zero conv state_out")?;
                        zero_rec_buf_in = upload_f32(&zero_rec_cpu, &device)
                            .context("alloc zero recurrent state_in")?;
                        zero_rec_buf_out = upload_f32(&zero_rec_cpu, &device)
                            .context("alloc zero recurrent state_out")?;
                        (
                            &zero_conv_in,
                            &zero_conv_out,
                            &zero_rec_buf_in,
                            &zero_rec_buf_out,
                        )
                    };
                    // ADR-015 iter74: route through DnPrefillArena at prefill
                    // (seq_len > 1) to eliminate per-layer pooled scratch
                    // allocations (~22/layer × 30 DN layers/prefill). Arena is
                    // owned by `forward_gpu_impl` and outlives every per-layer
                    // encoder commit, preventing the iter58b residency-
                    // rescission failure mode. Decode path (seq_len == 1)
                    // keeps the existing pooled variant (single-token
                    // thread-local pool is already optimal).
                    let (state_capture_view, conv_capture_view): (
                        Option<MlxBuffer>,
                        Option<MlxBuffer>,
                    ) = if linear_slot_idx != usize::MAX && kv_cache.la_capture_active() {
                        let slot = &kv_cache.linear_attn[linear_slot_idx];
                        (
                            slot.capture_states.clone(),
                            slot.conv_capture_states.clone(),
                        )
                    } else {
                        (None, None)
                    };
                    let state_capture_ref = state_capture_view.as_ref();
                    let conv_capture_ref = conv_capture_view.as_ref();
                    // Joint prefill: this layer's convolution and recurrence
                    // run once per lane segment, each from and into that
                    // lane's state (or its boundary checkpoint image).
                    let dn_runs = match (joint.as_ref(), joint_dn.as_ref()) {
                        (Some(plan), Some(scratch)) if linear_slot_idx != usize::MAX => Some(
                            scratch
                                .layer_runs(
                                    plan,
                                    &kv_cache.linear_attn[linear_slot_idx],
                                    linear_slot_idx,
                                )
                                .with_context(|| {
                                    format!("joint prefill DeltaNet runs layer {layer_idx}")
                                })?,
                        ),
                        (Some(_), _) => {
                            return Err(anyhow!(
                                "joint prefill: layer {layer_idx} has no DeltaNet cache slot"
                            ))
                        }
                        (None, _) => None,
                    };
                    ensure!(
                        dn_runs.is_none() || dn_prefill_arena.is_some(),
                        "joint prefill: DeltaNet layer {layer_idx} has no prefill arena"
                    );
                    let out = if let Some(arena) = dn_prefill_arena.as_mut() {
                        build_delta_net_layer_with_arena(
                            &device,
                            &mut registry,
                            &hidden,
                            attn,
                            conv_in_ref,
                            conv_out_ref,
                            state_in_ref,
                            state_out_ref,
                            arena,
                            chunk_allocs_arena.as_mut(),
                            // ADR-015 iter83: thread the ChunkInternalArena
                            // (lift mlx-native chunk-pipeline scratches).
                            chunk_internal_arena.as_mut(),
                            seq_len,
                            shape.hidden_size,
                            shape.n_k_heads,
                            shape.n_v_heads,
                            shape.d_k,
                            shape.d_v,
                            shape.conv_kernel,
                            shape.rms_norm_eps,
                            state_capture_ref,
                            conv_capture_ref,
                            dn_runs.as_deref(),
                            // iter91: thread the borrowed session into the
                            // DN helper.  The DN helper has only one
                            // LayerEncoder site (stage_a) so it can
                            // consume the borrow by value via the helper
                            // signature; we pass `as_mut()` here for
                            // symmetry with the FA call site above.
                            layer_session.as_mut(),
                            // ADR-040 Phase A2b-cont (2026-05-30) — per-slot
                            // identity threaded into the chunk/autoreg prefill
                            // dispatcher; SlotId(0) is byte-equivalent to
                            // pre-A2b-cont, SlotId(N>0) routes through the
                            // per-slot region via the helper's slice_view.
                            slot_id,
                        )
                        .with_context(|| format!("delta_net_with_arena layer {layer_idx}"))?
                    } else {
                        // Recovery-anchor capture routes DeltaNet through the
                        // legacy non-session helper below. If the previous
                        // quantized FFN was carried intra-K, its producer work
                        // is still encoded in the open session command buffer.
                        // Submit that producer before a separate encoder starts
                        // consuming `hidden`; otherwise the consumer can be
                        // committed ahead of its unsubmitted producer.
                        if session_carry_pending {
                            LayerEncoder::from_session_or_plain(&device, layer_session.as_mut())
                                .context("recovery-capture session handoff encoder")?
                                .fence_or_commit("layer.gdn.capture_handoff")
                                .context("submit carried FFN before recovery-capture DeltaNet")?;
                        }
                        // ADR-034 task #90 Step 3 (2026-05-21) — when the
                        // current LA slot has capture_states allocated
                        // (K=N spec-decode active), thread it through so
                        // the GDN decode kernel writes per-position
                        // recurrent state for partial-reject rollback.
                        // Step 4c (2026-05-21) — paired conv capture.
                        // Slot is byte-identical to pre-#90 when both
                        // captures are None.
                        build_delta_net_layer(
                            &device,
                            &mut registry,
                            &hidden,
                            attn,
                            conv_in_ref,
                            conv_out_ref,
                            state_in_ref,
                            state_out_ref,
                            seq_len,
                            shape.hidden_size,
                            shape.n_k_heads,
                            shape.n_v_heads,
                            shape.d_k,
                            shape.d_v,
                            shape.conv_kernel,
                            shape.rms_norm_eps,
                            state_capture_ref,
                            conv_capture_ref,
                            // ADR-040 Phase A2b-cont (2026-05-30) — per-slot
                            // identity.  Same contract as the arena variant.
                            slot_id,
                        )
                        .with_context(|| format!("delta_net layer {layer_idx}"))?
                    };

                    // --- Swap conv + recurrent ping-pong (O(1) pointer swap, zero copy) ---
                    if linear_slot_idx != usize::MAX {
                        let slot = &mut kv_cache.linear_attn[linear_slot_idx];
                        // ADR-040 M-QWEN: per-slot parity flip (was a whole-buffer swap

                        // that corrupted every OTHER active slot at N>=2 concurrent).

                        match joint.as_ref() {
                            Some(plan) => {
                                for lane in &plan.lanes {
                                    slot.swap_for_slot(lane.slot);
                                }
                            }
                            None => slot.swap_for_slot(slot_id),
                        }
                    }

                    out
                }
            };
            if let Some(t) = t_attn_start {
                let us = t.elapsed().as_micros() as u64;
                total_attn_us += us;
                match layer_gpu {
                    LayerWeightsGpu::LinearAttn { .. } => total_linear_attn_us += us,
                    LayerWeightsGpu::FullAttn { .. } => total_full_attn_us += us,
                }
            }

            // ADR-019 Phase 2 iter92 — note: the K-batch hold-vec
            // `attn_out_holds` is populated INSIDE
            // `build_gated_attn_layer` via the `out_seq_hold` parameter
            // we threaded above, capturing the FA bridge's per-call
            // device.alloc'd output (`out_seq`) BEFORE it falls out of
            // helper-scope.  The DN path's `attn_out` is pool-allocated
            // (no residency-set membership in the storage Arc, see
            // buffer.rs:122-130 / buffer_pool.rs:202) and does NOT
            // require a hold-vec push.
            //
            // ADR-015 iter94 Task #4 — defensive ARC-clone of `attn_out`
            // itself into the hold-vec.  iter93 final-report §"iter94
            // scope" item 4: the FA helper's linear-proj output (which
            // BECOMES `attn_out` after `apply_linear_projection_f32_pooled`
            // at gpu_full_attn.rs:2724) is a SEPARATE allocation from
            // the FA bridge's `out_seq` already held by `out_seq_hold`.
            // Pushing `attn_out.clone()` adds a sub-µs Arc clone and
            // ensures the linear-proj result outlives any in-flight
            // K-batched FFN CB that binds it.  Not yet evidence-confirmed
            // to fix iter93's drift (Phase B did NOT prove this is the
            // missing buffer) — pure defensive add.  Cleared at K-boundary
            // alongside the FA-helper-pushed entries (line ~3713 below).
            if seq_len > 1 {
                attn_out_holds.push(attn_out.clone());
            }

            // --- Fused residual + post-attention RMSNorm (1 encoder, 1 commit) ---
            // Replaces: residual_add_gpu (1 commit) + dispatch_rms_norm (1 commit)
            // with a single fused_residual_norm_f32 kernel (1 commit).
            // Saves 1 GPU sync per layer (80 total = ~24ms).
            //
            // The fused kernel computes:
            //   ffn_residual = hidden + attn_out          (write_sum=true path)
            //   ffn_input    = rms_norm(ffn_residual, w)  (normed_output)
            //
            // Qwen residual contract:
            //   ffn_residual = cur;                // after attn residual, BEFORE norm
            //   attn_post_norm = build_norm(cur);  // norm for FFN input only
            //   cur = build_layer_ffn(attn_post_norm);
            //   cur = ggml_add(cur, ffn_residual); // FFN residual is pre-norm
            let t_res_start = if decode_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let t_norm_start = if decode_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            // Wave 5b.22: DN-only outer-choreography total guard. Spans the
            // post-attn-norm + FFN-dispatch + post-FFN-residual block for
            // LinearAttn layers ONLY (48 of 64 in Qwen3.6 27B). Sums to the
            // `layer.linear_total` − DN-attn-buckets residual the W-5b.21
            // post-mortem flagged as 3,318 ms unattributed. Default-off via
            // separate `HF2Q_PROFILE_W5B22=1` gate; binary-identical when
            // unset (the Section::start_w5b22 RAII guard skips Instant::now
            // on the disabled path).
            let _w5b22_dn_outer_total = match layer_gpu {
                LayerWeightsGpu::LinearAttn { .. } => {
                    Some(super::wave5b8_profile::Section::start_w5b22(
                        super::wave5b8_profile::SectionKind::DnOuterChoreographyTotal,
                    ))
                }
                LayerWeightsGpu::FullAttn { .. } => None,
            };
            // Wave 5b.11: fused residual+norm encoder bucket. Counts both
            // linear-attn and full-attn layers; the W-5b.8 measurement
            // showed `layer.linear_total` had ~203 ms/layer unprofiled
            // beyond the wrapper-internal sub-buckets, and this is one of
            // the two candidate locations (the other is FFN dispatch).
            let _w5b11_post_attn_norm = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerPostAttnFusedNorm,
            );
            // Wave 5b.22: DN-only sister of `LayerPostAttnFusedNorm` so the
            // 64-layer aggregate can be subtracted into per-slot-kind
            // contributions for the residual attribution.
            let _w5b22_dn_post_attn_norm = match layer_gpu {
                LayerWeightsGpu::LinearAttn { .. } => {
                    Some(super::wave5b8_profile::Section::start_w5b22(
                        super::wave5b8_profile::SectionKind::DnOuterPostAttnNorm,
                    ))
                }
                LayerWeightsGpu::FullAttn { .. } => None,
            };
            let post_norm_w = match layer_gpu {
                LayerWeightsGpu::FullAttn { attn, .. } => &attn.post_attn_norm,
                LayerWeightsGpu::LinearAttn { attn, .. } => &attn.post_attn_norm,
            };
            let ffn_weights_gpu_peek = match layer_gpu {
                LayerWeightsGpu::FullAttn { ffn, .. } => ffn,
                LayerWeightsGpu::LinearAttn { ffn, .. } => ffn,
            };
            // Wave 5b.14: peek at FFN variant before opening encoder1 so we
            // can fuse the fused_residual_norm + DenseQ FFN dispatch into
            // a single command buffer (eliminates the inter-encoder
            // commit-and-wait per dense layer × 64 layers per prefill chunk).
            // W-5b.16 sunset: the `HF2Q_DENSE_Q_LEGACY` env gate was removed
            // after a 30/30 cross-path parity audit at PP4106; DenseQ now
            // unconditionally takes the fused path.
            //
            // ADR-015 iter57: extend the fused-encoder pattern to MoeQ.
            // The existing `build_moe_ffn_layer_gpu_q_into` already takes
            // `&mut CommandEncoder` and does NOT commit (added in iter40
            // territory).  At prefill (seq_len > 1), MoeQ's out_buf is
            // `device.alloc_buffer` (line 1989 of gpu_ffn.rs — iter40 fix
            // for residual-stream aliasing), so the cross-encoder
            // residual handoff to the next layer's `hidden` is safe.
            // Saves 1 commit_and_wait per MoE layer × N MoE layers per
            // prefill chunk (e.g. 30 DN-MoE + 10 FA-MoE = 40 saved per
            // pp4096 chunk on apex 35B-A3B-MoE).
            let denseq_fused_eligible = matches!(ffn_weights_gpu_peek, FfnWeightsGpu::DenseQ(_));
            let moeq_fused_eligible = matches!(ffn_weights_gpu_peek, FfnWeightsGpu::MoeQ(_));
            let any_fused_eligible = denseq_fused_eligible || moeq_fused_eligible;

            // ADR-019 Phase 2 iter90b H4b: lift `ffn_input_buf` and
            // `ffn_residual_buf` to a per-prefill arena (closes Codex
            // finding #2 — these MlxBuffers are bound into the FFN encoder
            // and per-layer drop is the iter58b residency-rescission risk
            // surface).  `MlxBuffer` is Arc-based (`buffer.rs:82` `impl
            // Clone`), so `.clone()` is cheap and the cloned handle keeps
            // the underlying allocation alive through the FFN encoder
            // commit.  At seq_len > 1 the arena is `Some`; at decode
            // (seq_len == 1) we fall through to the legacy per-call
            // `device.alloc_buffer` path (DROP_SITE per iter90b spec §1.1
            // / §5.2).
            let (ffn_input_buf, ffn_residual_buf) =
                if let Some(arena) = layer_boundary_arena.as_ref() {
                    arena.validate_fits(seq_len, h).with_context(|| {
                        format!("LayerBoundaryArena shape mismatch layer {layer_idx}")
                    })?;
                    (arena.ffn_input_buf.clone(), arena.ffn_residual_buf.clone())
                } else {
                    let ffn_input_buf = device
                        .alloc_buffer(
                            (seq_len * h) as usize * 4,
                            DType::F32,
                            vec![seq_len as usize, h as usize],
                        )
                        .map_err(|e| anyhow!("alloc ffn_input layer {layer_idx}: {e}"))?;
                    let ffn_residual_buf = device
                        .alloc_buffer(
                            (seq_len * h) as usize * 4,
                            DType::F32,
                            vec![seq_len as usize, h as usize],
                        )
                        .map_err(|e| anyhow!("alloc ffn_residual layer {layer_idx}: {e}"))?;
                    (ffn_input_buf, ffn_residual_buf)
                };

            // ADR-019 Phase 2 iter90: `fused_enc` is now `LayerEncoder` (env=0
            // → Plain(CommandEncoder); env=1 → Sessioned(EncoderSession)). The
            // dispatch helpers below take `&mut CommandEncoder` and reach it
            // via `enc.encoder()` on the LayerEncoder. The terminal commit
            // sites at the FFN-arm ends below route through
            // `LayerEncoder::fence_or_commit` (intra-K STAGE_FENCE),
            // `commit_and_wait_labeled` (K-boundary TERMINAL), or
            // `commit_unlabeled` (decode `seq_len == 1` DROP_SITE).
            let (ffn_residual, ffn_input, mut fused_enc) = {
                // iter91: thread the borrowed session into the FFN inline
                // encoder.  At env=0 (Plain) this is byte-identical to
                // pre-iter91 `LayerEncoder::new(&device)`.  At env=1 the
                // borrow is consumed for this stage and released at one
                // of the FFN-arm terminal commits below
                // (carry_into_next_stage / commit_and_wait_labeled /
                // commit_unlabeled), allowing the next layer's FA helper
                // to re-borrow `layer_session.as_mut()`.
                let mut enc = LayerEncoder::from_session_or_plain(&device, layer_session.as_mut())
                    .with_context(|| format!("enc fused_res_norm layer {layer_idx}"))?;
                dispatch_fused_residual_norm_f32(
                    enc.encoder(),
                    &mut registry,
                    device.metal_device(),
                    &hidden,                 // residual
                    &attn_out,               // input (to add)
                    post_norm_w,             // weight
                    &ffn_input_buf,          // normed_output = rms_norm(hidden + attn_out)
                    Some(&ffn_residual_buf), // sum_output = hidden + attn_out
                    seq_len,
                    h,
                    eps,
                )
                .with_context(|| format!("dispatch_fused_residual_norm_f32 layer {layer_idx}"))?;
                if any_fused_eligible {
                    // Keep the encoder open; the DenseQ / MoeQ branch below
                    // will dispatch the FFN body into the same command buffer
                    // and commit_and_wait once at the end.  Saves the
                    // inter-encoder GPU sync barrier per layer.
                    //
                    // ADR-015 iter57: MoeQ now joins DenseQ in this fused
                    // path (was 2-encoder pre-iter57).  The MoeQ FFN reads
                    // ffn_input + ffn_residual via the same encoder; the
                    // memory_barrier below enforces the RAW dependency
                    // (fused_residual_norm writes → MoeQ FFN reads).
                    enc.encoder().memory_barrier();
                    (ffn_residual_buf, ffn_input_buf, Some(enc))
                } else {
                    // Legacy 2-encoder path for Dense (F32) / Moe (F32-MoE).
                    // commit() without wait — Metal serial queue guarantees
                    // ordering; the FFN commit_and_wait() provides the
                    // eventual sync. Decode-path classification per spec
                    // §1.1 is DROP_SITE; commit_unlabeled preserves the
                    // pre-iter90 `enc.commit()` shape on the Plain variant
                    // and routes through `EncoderSession::commit_stage` on
                    // the Sessioned variant (which delegates to the same
                    // inner.commit() when no label is set).
                    enc.commit_unlabeled()
                        .with_context(|| format!("commit fused_res_norm (Dense/F32-MoE 2-encoder path) layer {layer_idx}"))?;
                    (ffn_residual_buf, ffn_input_buf, None)
                }
            };
            // ffn_residual = hidden + attn_out. We don't update `hidden` here —
            // it is overwritten unconditionally below after the FFN, and
            // `ffn_residual` is consumed directly by the residual-add path.
            if let Some(t) = t_res_start {
                total_residual_us += t.elapsed().as_micros() as u64;
            }
            if let Some(t) = t_norm_start {
                total_norm_us += t.elapsed().as_micros() as u64;
            }
            // Drop fused-norm bucket guard before FFN bucket starts so the
            // two sub-buckets are disjoint.
            drop(_w5b11_post_attn_norm);
            // Wave 5b.22: drop DN sister at the same boundary so its span
            // exactly mirrors the 64-layer-aggregate sister's.
            drop(_w5b22_dn_post_attn_norm);

            // --- FFN (takes normed ffn_input, not the pre-norm residual) ---
            let t_ffn_start = if decode_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            // Wave 5b.11: FFN dispatch bucket — for Qwen3.6 27B every layer
            // is MoeQ; the wall here includes the full MoE expert routing,
            // dispatch, expert MM, and combine (with residual folded in).
            let _w5b11_ffn_dispatch = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerFfnDispatch,
            );
            // Wave 5b.22: DN-only sister of `LayerFfnDispatch` to isolate
            // the linear-attn-layer FFN dispatch portion from the
            // 64-layer-aggregate bucket.
            let _w5b22_dn_ffn_dispatch = match layer_gpu {
                LayerWeightsGpu::LinearAttn { .. } => {
                    Some(super::wave5b8_profile::Section::start_w5b22(
                        super::wave5b8_profile::SectionKind::DnOuterFfnDispatch,
                    ))
                }
                LayerWeightsGpu::FullAttn { .. } => None,
            };
            let ffn_weights_gpu = ffn_weights_gpu_peek;
            // Steering at the FFN output needs that output without the residual.
            let mut steered = self.glp.is_none();
            let fold_residual: Option<&MlxBuffer> = if glp_writer_site {
                None
            } else {
                Some(&ffn_residual)
            };
            let ffn_out = match ffn_weights_gpu {
                FfnWeightsGpu::Dense(w) => {
                    debug_assert!(fused_enc.is_none(), "Dense path uses 2-encoder");
                    let m = cfg.intermediate_size.ok_or_else(|| {
                        anyhow!("dense FFN missing intermediate_size (layer {layer_idx})")
                    })?;
                    let shape = DenseFfnShape {
                        hidden_size: h,
                        intermediate_size: m,
                    };
                    // Fold the post-FFN residual add into the dense FFN command buffer,
                    // saving 1 commit_and_wait per dense layer (30 layers × 1 = 30 fewer
                    // GPU syncs per decode token).
                    build_dense_ffn_layer_gpu(
                        &device,
                        &mut registry,
                        &ffn_input,
                        w,
                        shape,
                        fold_residual,
                    )
                    .with_context(|| format!("dense_ffn layer {layer_idx}"))?
                }
                FfnWeightsGpu::DenseQ(w) => {
                    // Quantized dense path (production 27B DWQ GGUFs): weights stay as
                    // GGML blocks; quantized_matmul_ggml dequantizes on-the-fly.
                    // Residual folded in, same as Dense path.
                    //
                    // W-5b.14 fused-CB DenseQ path: same encoder as
                    // fused_residual_norm above, single commit_and_wait.
                    // W-5b.16 sunset: the `HF2Q_DENSE_Q_LEGACY=1` 2-encoder
                    // forensic A/B was removed; `denseq_fused_eligible`
                    // is unconditionally true for DenseQ above, so
                    // `fused_enc` is guaranteed Some here.
                    let mut enc = fused_enc.take().ok_or_else(|| {
                        anyhow!(
                            "DenseQ fused encoder missing at layer {layer_idx} \
                                 (denseq_fused_eligible invariant violated)"
                        )
                    })?;
                    let out = if seq_len > 1
                        && super::execution_dispatch::dense_q_split_profile_enabled()
                    {
                        // Diagnostic split-profile path takes CommandEncoder by
                        // value (gpu_ffn.rs:1466). Under HF2Q_ENCODER_SESSION=1
                        // the LayerEncoder is Sessioned and cannot be downgraded
                        // without breaking the session state machine — and
                        // mixing two diagnostic env gates is out of scope for
                        // iter90. Gate this path to env=0 explicitly; if both
                        // envs are set together, surface a clear error rather
                        // than silently switching paths.
                        let plain_enc = enc.try_into_inner_command_encoder().map_err(|_| {
                            anyhow!(
                                "HF2Q_PROFILE_DENSE_Q_SPLIT_COMMITS=1 is incompatible \
                                 with HF2Q_ENCODER_SESSION=1 (iter90 scope: profile path \
                                 takes CommandEncoder by value, layer {layer_idx})"
                            )
                        })?;
                        build_dense_ffn_layer_gpu_q_split_profile(
                            plain_enc,
                            &device,
                            &mut registry,
                            &ffn_input,
                            w,
                            fold_residual,
                            "layer.dense_ffn",
                        )
                        .with_context(|| {
                            format!("dense_ffn_q_split_profile fused layer {layer_idx}")
                        })?
                    } else {
                        // ADR-015 iter72: route through DenseFfnArena at prefill
                        // (seq_len > 1) to eliminate per-layer pooled scratch
                        // allocations.  Arena is owned by `forward_gpu_impl` and
                        // outlives every per-layer encoder commit, preventing the
                        // iter58b residency-rescission failure mode.  Decode path
                        // (seq_len == 1) keeps the existing pooled variant
                        // (single-token thread-local pool is already optimal).
                        // ADR-019 Phase 2 iter92: route through ring-buffered
                        // `out_slot` at prefill so the FINAL FFN output is
                        // arena-anchored (caller-owned, prefill-lifetime).
                        // Closes the iter91 race at `MLX_UNRETAINED_REFS=1`
                        // by preventing `removeAllocation:` from firing on the
                        // residency set at next-layer `hidden = ffn_out`
                        // reassignment while the prior layer's CB is still
                        // in flight.  Both `dense_ffn_arena` and
                        // `dense_ffn_output_ring` are Some at prefill
                        // (`seq_len > 1`); both None at decode.
                        let out = match (dense_ffn_arena.as_mut(), dense_ffn_output_ring.as_mut()) {
                            (Some(arena), Some(ring)) => {
                                let out_slot = ring.slot_mut(layer_idx as u32);
                                build_dense_ffn_layer_gpu_q_into_with_arena(
                                    enc.encoder(),
                                    &device,
                                    &mut registry,
                                    &ffn_input,
                                    w,
                                    fold_residual,
                                    arena,
                                    out_slot,
                                )
                                .with_context(|| {
                                    format!("dense_ffn_q_into_with_arena fused layer {layer_idx}")
                                })?
                            }
                            _ => build_dense_ffn_layer_gpu_q_into(
                                enc.encoder(),
                                &device,
                                &mut registry,
                                &ffn_input,
                                w,
                                fold_residual,
                            )
                            .with_context(|| format!("dense_ffn_q_into fused layer {layer_idx}"))?,
                        };
                        self.steer_layer(
                            enc.encoder(),
                            &device,
                            &mut registry,
                            layer_idx,
                            &out,
                            glp_writer_site.then_some(&ffn_residual),
                            seq_len,
                            h,
                        )?;
                        steered = true;
                        if seq_len == 1 {
                            // Decode path (DROP_SITE per spec §1.1).
                            // commit_unlabeled preserves pre-iter90 enc.commit()
                            // shape on Plain; routes through commit_stage on
                            // Sessioned.
                            enc.commit_unlabeled().with_context(|| {
                                format!("commit fused-DenseQ decode layer {layer_idx}")
                            })?;
                        } else if {
                            is_k_boundary |= window_scratch_full(pipelined_layers);
                            is_k_boundary
                        } {
                            // ADR-019 Phase 1: hold the LAST layer's
                            // FFN-terminal encoder open (skip commit_and_wait)
                            // so the output head can fold its dispatches into
                            // the same CB.  Fusion eligibility checked once
                            // before the loop; FFN-arm guard (MoeQ/DenseQ)
                            // satisfied here trivially.  Pool reset for the
                            // last layer is also skipped below.
                            //
                            // ADR-019 Phase 2 iter90 OQ2: phase1_fusion_env_eligible
                            // is already gated on !LayerEncoder::env_enabled(),
                            // so under env=1 the held branch is structurally
                            // unreachable. The assert keeps the invariant
                            // visible to future readers.
                            if phase1_fusion_env_eligible && (layer_idx + 1) == n_layers {
                                debug_assert!(
                                    !LayerEncoder::env_enabled(),
                                    "phase1_fusion_env_eligible must be false under env=1 (iter90 OQ2)"
                                );
                                let plain_enc =
                                    enc.try_into_inner_command_encoder().unwrap_or_else(|_| {
                                        unreachable!(
                                        "phase1_fusion_env_eligible ⇒ env=0 ⇒ LayerEncoder::Plain"
                                    )
                                    });
                                last_layer_held_enc = Some(plain_enc);
                            } else {
                                // K-boundary TERMINAL — drain the GPU.
                                let commit = if (layer_idx + 1) == n_layers {
                                    enc.commit_and_wait_labeled_terminal("layer.dense_ffn")
                                } else {
                                    enc.commit_and_wait_labeled("layer.dense_ffn")
                                };
                                commit.with_context(|| {
                                    format!("commit fused-DenseQ layer {layer_idx}")
                                })?;
                            }
                        } else {
                            // ADR-013 P20: K-batched FFN intra-K terminal —
                            // commit without waiting. The next K-boundary's
                            // commit_and_wait drains all in-flight CBs on the
                            // Metal serial queue, including this one.
                            //
                            // ADR-019 Phase 2 iter91 H2 CB-count reduction site:
                            // env=0 → CommandEncoder::commit_labeled (byte-
                            //   identical to pre-iter91 shape — Plain arm of
                            //   carry_into_next_stage delegates to
                            //   commit_labeled).
                            // env=1 → EncoderSession::encoder().memory_barrier()
                            //   ONLY — keeps the CB OPEN so the NEXT layer's
                            //   first dispatch (its FA / DN helper's stage_a
                            //   LayerEncoder) encodes into the SAME persistent
                            //   compute encoder.  This is the iter91 H2 primitive
                            //   that achieves factor-2x CB-count reduction
                            //   (proven structurally by
                            //   /opt/mlx-native/tests/encoder_session_cb_count_smoke.rs).
                            let carried = if pipelined_layers {
                                // Submit the layer now: the GPU runs it
                                // while the host encodes the next one.
                                enc.fence_or_commit("layer.dense_ffn")
                            } else {
                                enc.carry_into_next_stage("layer.dense_ffn")
                            };
                            carried.with_context(|| {
                                format!("carry DenseQ intra-K layer {layer_idx}")
                            })?;
                        }
                        out
                    };
                    out
                }
                FfnWeightsGpu::Moe(w_gpu) => {
                    debug_assert!(fused_enc.is_none(), "F32-Moe path uses 2-encoder");
                    let moe = cfg
                        .moe
                        .as_ref()
                        .ok_or_else(|| anyhow!("MoE FFN missing moe config (layer {layer_idx})"))?;
                    let shape = MoeFfnShape {
                        hidden_size: h,
                        num_experts: moe.num_experts,
                        num_experts_per_tok: moe.num_experts_per_tok,
                        moe_intermediate_size: moe.moe_intermediate_size,
                        shared_intermediate_size: moe.shared_expert_intermediate_size,
                    };
                    // F32 MoE path: needs CPU weights for per-expert slice extraction.
                    let w_cpu = match &layer_cpu.ffn() {
                        Qwen35FfnWeights::Moe(w) => w,
                        _ => return Err(anyhow!(
                            "layer {layer_idx} config says F32-MoE but weights are different variant"
                        )),
                    };
                    build_moe_ffn_layer_gpu(&device, &mut registry, &ffn_input, w_gpu, w_cpu, shape)
                        .with_context(|| format!("moe_ffn layer {layer_idx}"))?
                }
                FfnWeightsGpu::MoeQ(w_gpu) => {
                    // ADR-015 iter57: MoeQ now uses the fused-encoder path
                    // (was 2-encoder pre-iter57).  `fused_enc` is guaranteed
                    // Some here because `moeq_fused_eligible` matched MoeQ
                    // above and the fused encoder branch ran.
                    let mut enc = fused_enc.take().ok_or_else(|| {
                        anyhow!(
                            "MoeQ fused encoder missing at layer {layer_idx} \
                                 (moeq_fused_eligible invariant violated)"
                        )
                    })?;
                    let moe = cfg
                        .moe
                        .as_ref()
                        .ok_or_else(|| anyhow!("MoE FFN missing moe config (layer {layer_idx})"))?;
                    let shape = MoeFfnShape {
                        hidden_size: h,
                        num_experts: moe.num_experts,
                        num_experts_per_tok: moe.num_experts_per_tok,
                        moe_intermediate_size: moe.moe_intermediate_size,
                        shared_intermediate_size: moe.shared_expert_intermediate_size,
                    };
                    // Encode the entire MoE FFN (router + shared expert + gated
                    // expert projections + softmax_topk + silu_mul + weighted
                    // reduce + fused residual add) into the same command buffer
                    // as fused_residual_norm above.  Single commit_and_wait per
                    // MoE layer.  At prefill (seq_len > 1), the MoeQ output
                    // buffer is `device.alloc_buffer` (gpu_ffn.rs line 1989,
                    // iter40 fix), so it survives the per-layer pool reset
                    // and can safely become the next layer's residual stream.
                    // ADR-015 iter72: route through MoeFfnArena at prefill
                    // (seq_len > 1) to eliminate per-layer pooled scratch
                    // allocations.  Arena is owned by `forward_gpu_impl` and
                    // outlives every per-layer encoder commit, preventing the
                    // iter58b residency-rescission failure mode.  Decode path
                    // (seq_len == 1) keeps the existing pooled variant (the
                    // single-token thread-local pool is already optimal at
                    // decode granularity).
                    // ADR-019 Phase 2 iter92: route through ring-buffered
                    // `out_slot` (sister of the DenseQ arm above).  Closes
                    // the iter91 race for the MoE path that fired at
                    // q4_0-flat layer-15 in the iter91 H4 run.
                    let out = match (
                        joint.as_ref(),
                        moe_ffn_arena.as_mut(),
                        moe_ffn_output_ring.as_mut(),
                    ) {
                        (Some(_), _, Some(ring)) => {
                            // Joint prefill. Above
                            // `prefill_joint::MOE_ROW_EXACT_MIN_ROWS` rows the
                            // MoE FFN computes an output row from that input
                            // row alone, with one kernel family whatever the
                            // row count (`moe_prefill_rows_tests`). So one
                            // call over every row of the forward gives each
                            // segment of more than that many rows the bits
                            // of its own call, and streams the expert stacks
                            // once for all of them (and computes a shared
                            // prefix once). A shorter segment (a folded cue,
                            // a short resumed chunk) takes other kernels in
                            // its own forward, so it is built on its own
                            // scratch as that forward builds it, over the
                            // rows the forward-wide call wrote for it.
                            ensure!(
                                joint_scratch.len() == joint_segments.len(),
                                "joint prefill: MoE segment scratch is missing"
                            );
                            let width = h as usize;
                            let ring_slot = ring.slot_clone(layer_idx as u32);
                            if let Some(arena) = joint_moe_all.as_mut() {
                                let mut out_rows = ring_slot.clone();
                                build_moe_ffn_layer_gpu_q_into_with_arena(
                                    enc.encoder(),
                                    &device,
                                    &mut registry,
                                    &ffn_input,
                                    w_gpu,
                                    shape,
                                    fold_residual,
                                    arena,
                                    &mut out_rows,
                                    layer_idx,
                                )
                                .with_context(|| {
                                    format!("moe_ffn_q_into_with_arena joint layer {layer_idx}")
                                })?;
                                // The short segments below overwrite their
                                // rows of this call's output.
                                enc.encoder().memory_barrier();
                            }
                            for (segment, scratch) in
                                joint_segments.iter().zip(joint_scratch.iter_mut())
                            {
                                if segment.moe_row_exact() {
                                    ensure!(
                                        joint_moe_all.is_some(),
                                        "joint prefill: the forward-wide MoE scratch is missing"
                                    );
                                    continue;
                                }
                                let arena = scratch
                                    .moe
                                    .as_mut()
                                    .ok_or_else(|| anyhow!("joint prefill: MoE scratch is missing"))?;
                                ensure!(
                                    segment.runs.len() == 1,
                                    "joint prefill: a short MoE segment is not contiguous"
                                );
                                let first = segment.runs[0].first;
                                let rows_of = |buffer: &MlxBuffer| {
                                    super::prefill_joint::row_view(
                                        buffer,
                                        first,
                                        segment.rows,
                                        width,
                                    )
                                    .with_shape(vec![segment.rows as usize, width])
                                    .map_err(|e| anyhow!("joint prefill MoE rows: {e}"))
                                };
                                let x = rows_of(&ffn_input)?;
                                let residual = fold_residual.map(rows_of).transpose()?;
                                let mut out_rows = rows_of(&ring_slot)?;
                                build_moe_ffn_layer_gpu_q_into_with_arena(
                                    enc.encoder(),
                                    &device,
                                    &mut registry,
                                    &x,
                                    w_gpu,
                                    shape,
                                    residual.as_ref(),
                                    arena,
                                    &mut out_rows,
                                    layer_idx,
                                )
                                .with_context(|| {
                                    format!(
                                        "moe_ffn_q_into_with_arena layer {layer_idx} slot {} rows {:?}",
                                        segment.slot.0, segment.runs
                                    )
                                })?;
                            }
                            ring_slot
                        }
                        (Some(_), _, None) => {
                            return Err(anyhow!(
                                "joint prefill: MoE output ring missing at layer {layer_idx}"
                            ))
                        }
                        (None, Some(arena), Some(ring)) => {
                            let out_slot = ring.slot_mut(layer_idx as u32);
                            build_moe_ffn_layer_gpu_q_into_with_arena(
                                enc.encoder(),
                                &device,
                                &mut registry,
                                &ffn_input,
                                w_gpu,
                                shape,
                                fold_residual,
                                arena,
                                out_slot,
                                layer_idx,
                            )
                            .with_context(|| {
                                format!("moe_ffn_q_into_with_arena fused layer {layer_idx}")
                            })?
                        }
                        _ => build_moe_ffn_layer_gpu_q_into(
                            enc.encoder(),
                            &device,
                            &mut registry,
                            &ffn_input,
                            w_gpu,
                            shape,
                            fold_residual,
                            layer_idx,
                        )
                        .with_context(|| format!("moe_ffn_q_into fused layer {layer_idx}"))?,
                    };
                    self.steer_layer(
                        enc.encoder(),
                        &device,
                        &mut registry,
                        layer_idx,
                        &out,
                        glp_writer_site.then_some(&ffn_residual),
                        seq_len,
                        h,
                    )?;
                    steered = true;
                    if seq_len == 1 {
                        // Decode path (DROP_SITE per spec §1.1).
                        enc.commit_unlabeled().with_context(|| {
                            format!("commit fused-MoeQ decode layer {layer_idx}")
                        })?;
                    } else if {
                        is_k_boundary |= window_scratch_full(pipelined_layers);
                        is_k_boundary
                    } {
                        // ADR-019 Phase 1: see DenseQ fusion comment above.
                        // ADR-019 Phase 2 iter90 OQ2: phase1_fusion_env_eligible
                        // is gated on !LayerEncoder::env_enabled(); held branch
                        // is structurally unreachable under env=1.
                        if phase1_fusion_env_eligible && (layer_idx + 1) == n_layers {
                            debug_assert!(
                                !LayerEncoder::env_enabled(),
                                "phase1_fusion_env_eligible must be false under env=1 (iter90 OQ2)"
                            );
                            let plain_enc =
                                enc.try_into_inner_command_encoder().unwrap_or_else(|_| {
                                    unreachable!(
                                        "phase1_fusion_env_eligible ⇒ env=0 ⇒ LayerEncoder::Plain"
                                    )
                                });
                            last_layer_held_enc = Some(plain_enc);
                        } else {
                            let commit = if (layer_idx + 1) == n_layers {
                                enc.commit_and_wait_labeled_terminal("layer.moe_ffn")
                            } else {
                                enc.commit_and_wait_labeled("layer.moe_ffn")
                            };
                            commit
                                .with_context(|| format!("commit fused-MoeQ layer {layer_idx}"))?;
                        }
                    } else {
                        // ADR-013 P20: K-batched FFN intra-K terminal — commit
                        // without waiting. The next K-boundary's
                        // commit_and_wait drains all in-flight CBs on the
                        // Metal serial queue, including this one. Pool reset
                        // is also gated on is_k_boundary below so these
                        // pooled scratches are not recycled while still
                        // GPU-referenced.
                        //
                        // ADR-019 Phase 2 iter91 H2 CB-count reduction site
                        // (sister of DenseQ above): env=0 →
                        // CommandEncoder::commit_labeled (Plain arm of
                        // carry_into_next_stage); env=1 →
                        // EncoderSession::encoder().memory_barrier() ONLY,
                        // keeping the CB open for the next layer's FA / DN
                        // helper to encode into the same persistent compute
                        // encoder.
                        let carried = if pipelined_layers {
                            // Submit the layer now: the GPU runs it while
                            // the host encodes the next one.
                            enc.fence_or_commit("layer.moe_ffn")
                        } else {
                            enc.carry_into_next_stage("layer.moe_ffn")
                        };
                        carried
                            .with_context(|| format!("carry MoeQ intra-K layer {layer_idx}"))?;
                    }
                    out
                }
            };
            // A pipelined layer was submitted, not carried.
            session_carry_pending = encoder_session_enabled
                && seq_len > 1
                && !is_k_boundary
                && any_fused_eligible
                && !pipelined_layers;

            if let Some(t) = t_ffn_start {
                total_ffn_us += t.elapsed().as_micros() as u64;
            }
            // Drop FFN-dispatch bucket guard before post-residual bucket.
            drop(_w5b11_ffn_dispatch);
            // Wave 5b.22: drop DN sister at the same boundary.
            drop(_w5b22_dn_ffn_dispatch);

            // --- Residual after FFN ---
            // For MoeQ / DenseQ / Dense: residual is already folded into the FFN output.
            // For F32-MoE: still need a separate GPU add.
            let t_res2_start = if decode_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            // Wave 5b.11: post-FFN residual bucket. For MoeQ/DenseQ/Dense
            // this is a no-op match-arm pass (~ns); for F32-MoE this triggers
            // a separate GPU encoder. Bucket lets us confirm F32-MoE is not
            // silently engaged anywhere on the production-DWQ path.
            let _w5b11_ffn_post_res = super::wave5b8_profile::Section::start(
                super::wave5b8_profile::SectionKind::LayerFfnPostResidual,
            );
            // Wave 5b.22: DN-only sister of `LayerFfnPostResidual`. For
            // Qwen3.6 27B's MoeQ FFN this is a no-op (~ns) match-arm pass
            // — included for completeness so the residual subtraction has
            // zero unaccounted terms.
            let _w5b22_dn_ffn_post_res = match layer_gpu {
                LayerWeightsGpu::LinearAttn { .. } => {
                    Some(super::wave5b8_profile::Section::start_w5b22(
                        super::wave5b8_profile::SectionKind::DnOuterPostFfnResidual,
                    ))
                }
                LayerWeightsGpu::FullAttn { .. } => None,
            };
            // Keep a clone for the optional layer dump below; only paid when dump is active.
            let ffn_out_for_dump = if dump_layer_n().is_some() || super::dump_bisect::is_enabled() {
                Some(ffn_out.clone())
            } else {
                None
            };
            hidden = if !steered {
                // The arms above that commit on their own: diagnostics and
                // unquantized FFNs.
                let folded = !glp_writer_site && !matches!(ffn_weights_gpu, FfnWeightsGpu::Moe(_));
                let mut enc = device
                    .command_encoder()
                    .map(crate::inference::native_observation::encoder)
                    .context("enc GLP layer")?;
                self.steer_layer(
                    &mut enc,
                    &device,
                    &mut registry,
                    layer_idx,
                    &ffn_out,
                    (!folded).then_some(&ffn_residual),
                    seq_len,
                    h,
                )?;
                enc.commit_and_wait().context("commit GLP layer")?;
                ffn_out
            } else {
                match ffn_weights_gpu {
                    FfnWeightsGpu::MoeQ(_) | FfnWeightsGpu::Dense(_) | FfnWeightsGpu::DenseQ(_) => {
                        // Residual already folded in build_moe_ffn_layer_gpu_q /
                        // build_dense_ffn_layer_gpu / build_dense_ffn_layer_gpu_q
                        // (all called with add_residual=Some).
                        ffn_out
                    }
                    _ => residual_add_gpu(&ffn_residual, &ffn_out, &device, &mut registry)
                        .with_context(|| format!("residual ffn layer {layer_idx}"))?,
                }
            };
            if let Some(t) = t_res2_start {
                total_residual_us += t.elapsed().as_micros() as u64;
            }

            // ----------------------------------------------------------
            // ADR-054 per-family calibration capture (#300): read the
            // complete post-layer residual — the exact tensor the
            // `residual_stream_post_layer` steering block above mutates —
            // at the target layer, LAST sequence position, host-side f32.
            // Single layer, prefill discipline (fresh cache per prompt is
            // the caller's contract); the same loop point the reference
            // `LayerActivations::layer_outputs` capture downloads at
            // below, but only the last row and only at the target layer
            // (the cheap capture path — parity-pinned against the
            // reference by test). Off unless a capture was threaded in.
            if let Some(cap) = residual_capture.as_mut() {
                if cap.layer == layer_idx as usize {
                    if seq_len == 1 {
                        wait_for_committed_gpu_work(device)
                            .context("calibration residual capture wait")?;
                    }
                    let byte_offset = ((seq_len as u64 - 1) * h as u64) * 4;
                    let last_row = hidden.slice_view(byte_offset, h as usize);
                    let row = download_f32(&last_row).with_context(|| {
                        format!("calibration residual capture layer {layer_idx}")
                    })?;
                    anyhow::ensure!(
                        row.len() == h as usize,
                        "calibration residual capture: last row has {} f32, expected {}",
                        row.len(),
                        h
                    );
                    cap.out.clear();
                    cap.out.extend_from_slice(&row);
                }
            }

            // ----------------------------------------------------------
            // Wedge-4c.5: Qwen3-VL DeepStack post-FFN-residual injection.
            //
            // At LM layer `il < n_deepstack`, add the deepstack chunk for layer il
            // (a `[n_image_tokens, hidden]` F32 tensor) to `hidden` at
            // exactly the image-token positions; non-image positions
            // are unchanged. We dispatch `image_token_residual_add_gpu`
            // which is a single-kernel position-gated in-place add.
            //
            // Skip path when `deepstack` is None OR the layer is
            // beyond `n_deepstack` (the guard for `il >= n_deepstack`
            // that the spec demands — the Qwen3-VL contract is that
            // the FIRST `n_deepstack` LM layers receive injection,
            // every later layer is unchanged).
            //
            // Zero-overhead for non-Qwen3-VL paths (`deepstack=None`):
            // the entire branch compiles to a None check and an early
            // skip — no encoder allocation, no dispatch, no readback.
            if let Some(ds) = deepstack {
                if (layer_idx as usize) < ds.chunks.len() {
                    // Per-layer encoder so we don't conflict with any
                    // FFN-fold encoder still in flight on the residual
                    // bucket (residual_add_gpu commits its own
                    // encoder).
                    let mut ds_enc = device
                        .command_encoder().map(crate::inference::native_observation::encoder)
                        .with_context(|| format!("wedge4c5 deepstack encoder layer {layer_idx}"))?;
                    crate::inference::vision::image_token_residual_add
                        ::image_token_residual_add_gpu(
                            &mut ds_enc,
                            &mut registry,
                            &device,
                            &hidden,
                            ds.chunks[layer_idx as usize],
                            &ds.image_token_positions,
                            seq_len,
                            ds.image_token_positions.len() as u32,
                            h,
                        )
                        .with_context(|| {
                            format!("wedge4c5 deepstack add layer {layer_idx}")
                        })?;
                    ds_enc
                        .commit_and_wait()
                        .with_context(|| format!("wedge4c5 deepstack commit layer {layer_idx}"))?;
                }
                // For layer_idx >= n_deepstack: NO injection. This is
                // the byte-identity contract for layers past the
                // deepstack range — pinned by
                // `qwen35_deepstack_layers_past_n_unaffected`.
            }

            // Drop post-FFN-residual bucket guard before the layer dump
            // and capture work, neither of which is on the production hot
            // path under the W-5b.11 bench (capture target unbound, dump
            // env unset).
            drop(_w5b11_ffn_post_res);
            // Wave 5b.22: drop DN sister + DN outer-total guards at the
            // same boundary so the totals exclude layer dump / capture
            // paths (neither on the production hot path).
            drop(_w5b22_dn_ffn_post_res);
            drop(_w5b22_dn_outer_total);

            // Both capture modes read only after this selected layer's FFN
            // terminal boundary wait. Single-row forwards retain their existing
            // checked queue drain before the host copy.
            if let Some(target) = capture.as_mut() {
                match target {
                    ForwardCapture::Activations(acts) => match captured_input {
                        Some(input) => {
                            if seq_len == 1 {
                                wait_for_committed_gpu_work(device)
                                    .context("activation capture wait")?;
                            }
                            acts.layer_inputs.push(
                                download_f32(&input).context("capture layer_input download")?,
                            );
                            acts.layer_outputs.push(
                                download_f32(&hidden).context("capture layer_output download")?,
                            );
                        }
                        None => {
                            acts.layer_inputs.push(Vec::new());
                            acts.layer_outputs.push(Vec::new());
                        }
                    },
                    ForwardCapture::DFlash(session) => {
                        if let Some(index) = session.capture_index_for(layer_idx) {
                            if seq_len == 1 {
                                wait_for_committed_gpu_work(device)
                                    .context("DFlash capture wait")?;
                            }
                            anyhow::ensure!(hidden.dtype() == DType::F32,
                                "DFlash capture hidden dtype must be F32");
                            session.write_layer_slab(index, hidden.as_slice::<f32>()?)
                                .context("write waited DFlash capture layer")?;
                        }
                    }
                }
            }

            // --- Optional dump (HF2Q_DUMP_LAYER_N env gate) ---
            if let Some(dump_n) = dump_layer_n() {
                if layer_idx <= dump_n {
                    dump_hidden_stats(&format!("layer{layer_idx}"), &hidden, seq_len, h);
                }
                if layer_idx == dump_n {
                    // Also dump attn_out and ffn_out for the target layer.
                    dump_hidden_stats(&format!("layer{layer_idx}_attn_out"), &attn_out, seq_len, h);
                    if let Some(ref fo) = ffn_out_for_dump {
                        dump_hidden_stats(&format!("layer{layer_idx}_ffn_out"), fo, seq_len, h);
                    }
                }
            }

            // --- ADR-015 iter61a-3: per-op bisection dumps (HF2Q_DUMP_LAYER) ---
            // Whole-buffer dumps for cold-vs-cold byte-diff bisection.
            if super::dump_bisect::is_enabled() {
                super::dump_bisect::dump(
                    bisect_step,
                    Some(layer_idx),
                    "attn_out",
                    &attn_out,
                    &[seq_len as usize, h as usize],
                    &device,
                );
                if let Some(ref fo) = ffn_out_for_dump {
                    super::dump_bisect::dump(
                        bisect_step,
                        Some(layer_idx),
                        "ffn_out",
                        fo,
                        &[seq_len as usize, h as usize],
                        &device,
                    );
                }
                super::dump_bisect::dump(
                    bisect_step,
                    Some(layer_idx),
                    "layer_out",
                    &hidden,
                    &[seq_len as usize, h as usize],
                    &device,
                );
            }

            // --- HF2Q_DUMP_LAYER_ACTIVATIONS binary dump ---
            // Writes last-token hidden state as f32 to <prefix>NN.bin after each layer.
            if let Some(ref prefix) = dump_layer_activations_prefix() {
                let path = format!("{prefix}{:02}.bin", layer_idx);
                dump_layer_bin(&path, &hidden, seq_len, h);
            }

            // W-5b.15: per-layer prefill arena reset.
            //
            // At prefill (seq_len > 1), the dense-Q FFN, attention pre-norms,
            // imrope, and DeltaNet `apply_proj` allocate ~1 GB of pool-scoped
            // scratches per dense layer at the Qwen3.6-27B working set
            // (M=4096, h=5120, m=17408).  Without a per-layer reset, the pool
            // accumulates ~33 GB by layer 33 and overruns Metal's residency-set
            // quota — the W-5b.14 architectural-limit failure.
            //
            // Lifetime safety:
            // * Same-layer locals (`attn_out`, `q_normed`, `ffn_residual_buf`,
            //   `ffn_input_buf`, FFN gate/up/hidden scratches, etc.) are bound
            //   inside this loop body and dropped at the closing brace below.
            // * `hidden` is the only ARC clone that crosses iteration boundary.
            //   At prefill, the dense-Q FFN's `_into_pooled` variant writes its
            //   FINAL output to a `device.alloc_buffer` (W-5b.15 split — see
            //   `gpu_ffn::build_dense_ffn_layer_gpu_q_into_pooled` doc-comment),
            //   so `hidden`'s underlying storage is NOT in the pool's free list
            //   after this reset and cannot be aliased by the next layer's
            //   pool allocations.
            // * The encoder for THIS layer was `commit_and_wait`'d above, so
            //   no in-flight Metal work references the pool's in-use list.
            //
            // Gating: `HF2Q_DENSE_Q_ARENA_RESET=0` reverts to the W-5b.14
            // pre-reset behavior (dense-Q `_into_device` for prefill scratches,
            // no per-layer reset).  Default ON.  Decode (seq_len == 1) is a
            // no-op here in spirit — `forward_gpu_greedy` already issues a
            // per-token `reset_decode_pool` at the top of every token, and
            // calling reset again after each layer is harmless because the
            // pool's `in_use` list contains only this-layer allocations.  We
            // skip the redundant call at decode for clarity and to leave the
            // W-5b.10/W-5b.14 decode profiling unchanged.
            // ADR-013 P20: pool reset gated on is_k_boundary. At K=1 (default)
            // every layer resets, matching W-5b.15 behaviour. At K>1 the reset
            // fires only at the K-th layer in each window — pooled scratches
            // for the K-window stay in `in_use` until the K-boundary's
            // commit_and_wait drains all in-flight CBs, then the reset moves
            // them all back to the free list at once.
            //
            // ADR-019 Phase 1: when this layer's encoder is being HELD for
            // fusion with the output head (last layer + eligibility), the
            // K-boundary commit_and_wait has NOT happened yet — pool reset
            // would move still-GPU-referenced scratches to the free list and
            // re-trip the iter58b residency-rescission failure mode (F2/F7).
            // The output head's terminal commit_and_wait drains them; the
            // next forward call's `reset_decode_pool` (decode) or
            // `reset_for_prefill_chunk` (next prefill chunk) reclaims the
            // pool — one prefill of held scratches is below the W-5b.14
            // 33 GB residency-quota ceiling for production fixtures.
            if seq_len > 1 {
                super::decode_pool::note_layer_scratch(
                    super::decode_pool::issued_total() - layer_scratch_before,
                    layer_scratch_bound,
                );
            }
            if seq_len > 1
                && is_k_boundary
                && last_layer_held_enc.is_none()
                && layer_scratch_resets()
            {
                // Both requirements: successful K drain AND last access to
                // issued scratch. Outer FA/DN/FFN arenas/params, positions,
                // residual ring and durable returned parents are DIRECT roots.
                // Pooled DN attn_out is consumed by this layer's FFN; surviving
                // hold clones only Drop after this point, never read/replay.
                super::decode_pool::checked_reset_for_prefill_chunk()?;
            }

            // ADR-019 Phase 2 iter92 — drain attn_out hold-vec at K-boundary.
            //
            // After the K-boundary's `commit_and_wait_labeled` (DenseQ
            // line ~3231 / MoeQ line ~3375 above) drains the GPU, all CBs
            // from this K-batch are complete and the held `attn_out`
            // ARC-clones are no longer needed for in-flight CB safety.
            // Clear the Vec — the underlying device.alloc'd buffers now
            // drop their final ARC and `removeAllocation:` fires, but
            // there are NO in-flight CBs that reference them, so the
            // race cannot manifest.  Skip the drain when the held-encoder
            // path is engaged (last layer, output-head fusion): the
            // commit_and_wait hasn't happened yet at this point and the
            // Vec must be held until the output-head's terminal commit
            // completes (drained below the for-loop).
            if seq_len > 1 && is_k_boundary && last_layer_held_enc.is_none() {
                attn_out_holds.clear();
                // ADR-015 iter95 — clear the per-layer `hidden` hold-vec at the
                // same K-boundary.  Mirrors `attn_out_holds` exactly: the K-
                // boundary `commit_and_wait_labeled` has drained the GPU, so
                // every CB in this K-window is complete and the held `hidden`
                // ARC clones are safe to drop.  See `hidden_holds` decl
                // (~line 2671) for full root-cause.  Held-encoder fusion
                // path skips this drain (same gate as attn_out_holds) so
                // the output-head's terminal commit drains both Vecs.
                hidden_holds.clear();
            }
        }

        // ADR-015 iter94 Task #3 — clear the dump_bisect drainer pointer
        // before `layer_session` may be dropped or moved below.  Idempotent
        // when never installed.
        if dump_bisect_active {
            super::dump_bisect::clear_active_session();
        }

        if decode_profile {
            let total_us = total_attn_us + total_ffn_us + total_norm_us + total_residual_us;
            eprintln!(
                "[DECODE_PROFILE] linear_attn={:.1}ms full_attn={:.1}ms ffn={:.1}ms norm={:.1}ms residual={:.1}ms total_layers={:.1}ms",
                total_linear_attn_us as f64 / 1000.0,
                total_full_attn_us as f64 / 1000.0,
                total_ffn_us as f64 / 1000.0,
                total_norm_us as f64 / 1000.0,
                total_residual_us as f64 / 1000.0,
                total_us as f64 / 1000.0,
            );
        }

        // Wave 5b.8: print per-section profile summary and reset
        // accumulators. Gated on `HF2Q_PROFILE_W5B8=1`; no-op otherwise.
        super::wave5b8_profile::w5b8_print_and_reset(&format!(
            "forward_gpu seq_len={} layers={}",
            seq_len,
            self.layers.len()
        ));
        print_and_reset_cb_profile(&format!(
            "forward_gpu seq_len={} layers={}",
            seq_len,
            self.layers.len()
        ));

        // Stamp shape metadata onto the activation capture (ADR-012 P9b).
        if let Some(ForwardCapture::Activations(acts)) = capture.as_mut() {
            acts.num_layers = self.layers.len() as u32;
            acts.seq_len = seq_len;
            acts.hidden_size = h as u32;
        }

        if let Some(out) = hidden_out.as_mut() {
            **out = Some(hidden.clone());
        }

        // ---- Step 3: final output head → logits ----
        let t_output_head = if decode_profile {
            Some(std::time::Instant::now())
        } else {
            None
        };
        // ADR-019 Phase 1 defense: eligibility above gates on
        // `OutputHeadMode::Last`, so the held encoder can only ever be
        // Some when we are about to run the Last arm.  If a future
        // refactor relaxes the eligibility predicate without updating
        // every output-head arm to consume the held encoder, drain it
        // here rather than dropping uncommitted (which would leak a
        // CB and silently re-trip F2 if any pooled scratch is reused).
        //
        // ADR-005 iter-25: `TopK` mode is decode-only (seq_len == 1) and
        // `phase1_fusion_env_eligible` already gates on `seq_len > 1`, so
        // the held encoder is always None for TopK. The defense below
        // does not list TopK as an "encoder consumer" for that reason.
        debug_assert!(
            last_layer_held_enc.is_none() || matches!(output_head_mode, OutputHeadMode::Last),
            "ADR-019 Phase 1: held encoder requires OutputHeadMode::Last"
        );
        if !matches!(output_head_mode, OutputHeadMode::Last) {
            if let Some(mut enc) = last_layer_held_enc.take() {
                enc.commit_and_wait_labeled("layer.last.fusion_fallback")
                    .context("commit fallback for held last-layer encoder")?;
            }
        }
        let logits = match output_head_mode {
            OutputHeadMode::All => {
                if let Some(out) = nextn_hidden_out.as_mut() {
                    if let Some(logits_out) = logits_buffer_out.as_mut() {
                        let (logits, normed) = apply_output_head_gpu_into_buf_and_normed(
                            None,
                            &device,
                            &mut registry,
                            &hidden,
                            &output_head,
                            seq_len,
                            h,
                            cfg.vocab_size,
                            eps,
                            true,
                        )
                        .context("apply_output_head_gpu buffer with nextn hidden")?;
                        **out = Some(normed);
                        **logits_out = Some(logits);
                        Vec::new()
                    } else {
                        let (logits, normed) = apply_output_head_gpu_with_nextn_hidden(
                            &device,
                            &mut registry,
                            &hidden,
                            &output_head,
                            seq_len,
                            h,
                            cfg.vocab_size,
                            eps,
                        )
                        .context("apply_output_head_gpu with nextn hidden")?;
                        **out = Some(normed);
                        logits
                    }
                } else {
                    apply_output_head_gpu(
                        &device,
                        &mut registry,
                        &hidden,
                        &output_head,
                        seq_len,
                        h,
                        cfg.vocab_size,
                        eps,
                    )
                    .context("apply_output_head_gpu")?
                }
            }
            OutputHeadMode::Last => {
                if let Some(out) = nextn_hidden_out.as_mut() {
                    let (logits, normed) = apply_output_head_gpu_last_with_nextn_hidden(
                        last_layer_held_enc.take(),
                        &device,
                        &mut registry,
                        &hidden,
                        &output_head,
                        seq_len,
                        h,
                        cfg.vocab_size,
                        eps,
                    )
                    .context("apply_output_head_gpu_last_with_nextn_hidden")?;
                    **out = Some(normed);
                    logits
                } else {
                    apply_output_head_gpu_last(
                        last_layer_held_enc.take(),
                        &device,
                        &mut registry,
                        &hidden,
                        &output_head,
                        seq_len,
                        h,
                        cfg.vocab_size,
                        eps,
                    )
                    .context("apply_output_head_gpu_last")?
                }
            }
            // Wedge-3 / ADR-005 iter-216 Phase A: chat-as-embedder.  Skip
            // lm_head; return the RMSNormed last-token hidden state in F32.
            // L2 normalization is applied by `Qwen35Model::forward_embed_last`
            // (the public wrapper) — keeping it CPU-side avoids a one-off
            // kernel for the embed path.
            OutputHeadMode::EmbedLast => apply_output_norm_only_last(
                &device,
                &mut registry,
                &hidden,
                &output_head,
                seq_len,
                h,
                eps,
            )
            .context("apply_output_norm_only_last (forward_embed_last)")?,
            // ADR-005 iter-25: GPU top-K sampling path.  Same RMSNorm + Q4
            // lm_head pipeline as `Last`, but the post-commit logits buffer
            // is fed into `dispatch_top_k_f32` for an in-GPU partial sort
            // and only top-K (index, value) pairs come back to host. The
            // caller must thread a non-`None` `topk_out` to receive the
            // result; if `topk_out` is `None`, we error rather than
            // silently dropping the top-K result.
            OutputHeadMode::TopK { k } => {
                let pair = apply_output_head_gpu_last_topk(
                    None, // TopK is seq_len==1; never holds the fused encoder.
                    &device,
                    &mut registry,
                    &hidden,
                    &output_head,
                    seq_len,
                    h,
                    cfg.vocab_size,
                    eps,
                    k,
                )
                .context("apply_output_head_gpu_last_topk")?;
                let slot = topk_out.ok_or_else(|| {
                    anyhow!(
                        "forward_gpu_impl: OutputHeadMode::TopK requires a non-None \
                         topk_out out-parameter to receive (indices, values)"
                    )
                })?;
                *slot = Some(pair);
                Vec::new()
            }
        };
        if let Some(plan) = joint.as_ref() {
            // The other rows a lane's own forwards project: each earlier
            // lane's last row, and the last content row of a lane that folds
            // its cue (the checkpoint's logits). The head above drained every
            // layer, so `hidden` is settled; the last lane's last row is the
            // forward's own.
            let last_lane = plan.lanes.len() - 1;
            let mut lane_logits = Vec::with_capacity(plan.lanes.len());
            for (index, lane) in plan.lanes.iter().enumerate() {
                let mut head = |row: u32| {
                    apply_output_head_gpu_last(
                        None,
                        &device,
                        &mut registry,
                        &hidden,
                        &output_head,
                        row + 1,
                        h,
                        cfg.vocab_size,
                        eps,
                    )
                    .with_context(|| format!("joint prefill lane {index} logits of row {row}"))
                };
                let boundary = lane.boundary_row().map(&mut head).transpose()?;
                let last = if index == last_lane {
                    ensure!(
                        lane.last_row() + 1 == seq_len,
                        "joint prefill: the last lane does not end the forward"
                    );
                    Vec::new()
                } else {
                    head(lane.last_row())?
                };
                lane_logits.push(super::prefill_joint::LaneLogits { last, boundary });
            }
            super::prefill_joint::publish_logits(lane_logits);
        }
        if let Some(t) = t_output_head {
            eprintln!(
                "[DECODE_PROFILE] output_head={:.1}ms",
                t.elapsed().as_micros() as f64 / 1000.0
            );
        }
        // ADR-019 Phase 2 iter92 — final drain of attn_out hold-vec.
        //
        // The output-head's terminal `commit_and_wait_labeled` (above)
        // drains every CB submitted for this prefill, so the held
        // `attn_out` ARC-clones are now safe to drop.  Explicit drop
        // documents the lifetime contract and ensures the deferred
        // `removeAllocation:` calls fire before the function returns
        // (good hygiene; not strictly required for correctness because
        // the implicit drop at end-of-scope would do the same a few
        // statements later).
        drop(attn_out_holds);
        // ADR-015 iter95 — symmetric final drain of `hidden_holds`.
        // Same reasoning as `attn_out_holds`: the output-head's
        // terminal commit drained the GPU, so all bound `hidden`
        // buffers in the held vec are safe to release.
        drop(hidden_holds);

        // ---- ADR-019 Phase 2 iter91 Worker B (H2 production CB-count probe) ----
        // Emit the post/delta line right before returning. The session has been
        // dropped already (drained at the output-head terminal commit_and_wait
        // above), so the delta covers the full prefill from the top-of-call
        // capture through the output-head commit. See top-of-fn block for
        // `dump_cb_count` / `cb_count_pre` definitions.
        if dump_cb_count {
            let cb_count_post = mlx_native::cmd_buf_count();
            eprintln!(
                "hf2q::cb_count: forward_gpu_impl pre={} post={} delta={} seq_len={}",
                cb_count_pre,
                cb_count_post,
                cb_count_post.saturating_sub(cb_count_pre),
                seq_len,
            );
        }
        pool_operation.complete()?;
        Ok(logits)
    }

    /// Greedy decode variant of `forward_gpu` — returns a single token ID.
    ///
    /// Identical to `forward_gpu` for the layer loop, but replaces the final
    /// `apply_output_head_gpu` (which downloads `vocab_size * 4` ≈ 600 KB) with
    /// `apply_output_head_gpu_greedy` (GPU argmax → downloads 4 bytes).
    ///
    /// Only valid for `tokens.len() == 1` (single-step decode, temperature=0).
    /// ADR-040 Phase B4d (2026-05-30) — greedy decode entry with
    /// `slot_id: SlotId` threaded through to the per-layer FA + DN
    /// dispatch sites.  `SlotId(0)` preserves pre-B4d single-seq
    /// byte-identical behaviour (H168); `SlotId(N>0)` with
    /// `N < kv_cache.n_seqs` routes the per-layer K/V writes through
    /// slot N's region via the same `slice_view` discipline B4b
    /// established at the prefill decode-entry surface.
    ///
    /// Bounds-first per A2b iter-1.5 cfa-finding-F5: the four
    /// internal `apply_gated_attn_layer_decode_into` + `build_gated_attn_layer`
    /// + `build_delta_net_layer_decode_into` + `build_delta_net_layer`
    /// callsites receive `slot_id` verbatim; the kernel-dispatcher
    /// bounds check inherited from B4a-cont fires BEFORE any GPU
    /// allocation runs.
    pub fn forward_gpu_greedy(
        &self,
        tokens: &[u32],
        positions_flat: &[i32],
        kv_cache: &mut HybridKvCache,
        // ADR-040 Phase B4d (2026-05-30) — see B4b §6.1.20 for the
        // `slot_id` contract on the decode-entry surface; the
        // greedy-fast-path siblings (FA at :5293 + :5612 + DN at
        // :5380 + :5716) now receive `slot_id` verbatim.
        slot_id: SlotId,
    ) -> Result<u32> {
        let _native_input = crate::inference::native_observation::qwen_input(
            "qwen35.greedy.actual_tokens",slot_id.0,tokens.len(),positions_flat);
        let pool_operation = super::decode_pool::profile::Operation::enter(self as *const _ as usize)?;
        if super::decode_pool::profile::selected() { self.ensure_gpu_cache_primed()?; }
        debug_assert_eq!(
            tokens.len(),
            1,
            "forward_gpu_greedy: tokens must be length 1"
        );
        if tokens.is_empty() {
            return Err(anyhow!("forward_gpu_greedy: tokens must be non-empty"));
        }
        // Reset the thread-local arena pool at the top of every decode token.
        // Layer dispatch helpers (build_delta_net_layer, build_moe_ffn_layer_gpu_q,
        // build_gated_attn_layer + their helpers) allocate scratch buffers from
        // the pool via `pooled_alloc_buffer`; the locals fall out of scope at
        // function exit, and this reset moves the pool's ARC clones back to
        // the free list for the next token's reuse.  Closes the ADR-012
        // §Optimize / Task #15 MoE dwq46 0.90× decode parity gap.
        // Prior call drained and returned; its pooled positions/scratch have
        // no future use. Persistent DecodeBuffers are direct device roots.
        super::decode_pool::checked_reset_decode_pool()?;
        let seq_len = tokens.len() as u32;
        let expected_pos_len = 4 * seq_len as usize;
        if positions_flat.len() != expected_pos_len {
            return Err(anyhow!(
                "forward_gpu_greedy: positions_flat.len() = {} != 4 * seq_len = {}",
                positions_flat.len(),
                expected_pos_len
            ));
        }

        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let self_ptr = self as *const _ as *const ();

        // Populate GPU cache (same as forward_gpu).
        GPU_CACHE.with(|cell| -> Result<()> {
            let mut cache = cell.borrow_mut();
            if cache
                .as_ref()
                .map_or(true, |cache| !gpu_cache_matches_model(cache, self))
            {
                super::decode_pool::profile::before_device_creation(self as *const _ as usize)?;
                let device = MlxDevice::new().context("forward_gpu_greedy: MlxDevice::new")?;
                super::decode_pool::profile::bind(self as *const _ as usize, &device)?;
                let mut registry = new_model_registry(self)?;
                // Wave 5b.10: register flash_attn_prefill kernel family for
                // the Qwen3.5 FA prefill path (replaces legacy `sdpa`).
                mlx_native::ops::flash_attn_prefill::register(&mut registry);
                // Register flash_attn_vec for decode-path SDPA; see the sister
                // registration above. This closes the long-context decode gap.
                mlx_native::ops::flash_attn_vec::register(&mut registry);
                // Wedge-4c.5: register the LM-side image-token residual
                // add shader (idempotent; gated by deepstack=Some).
                crate::inference::vision::image_token_residual_add
                    ::register_image_token_residual_add_shader(&mut registry);
                let layer_weights = self.upload_layer_weights_gpu(&device)?;
                // W-5b.7 iter 2: residency-aware uploads for lm_head and norm.
                let (lm_head, lm_head_ggml_type) = self.materialize_output_head_weight(&device)?;
                let output_head = OutputHeadGpu {
                    norm_w: upload_f32_weight(&self.output_norm, &device)
                        .context("upload output_norm")?,
                    lm_head,
                    lm_head_ggml_type,
                    prepared_m32: Default::default(),
                };
                let prepared_scratch = super::prepared_scratch::ExecutionScratch::new(
                    &device, prepared_execution_scratch_bytes(&self.cfg, &layer_weights, &output_head)?,
                );
                *cache = Some(ForwardGpuCache {
                    model_ptr: self_ptr,
                    device,
                    registry,
                    layer_weights,
                    output_head,
                    prepared_scratch,
                    decode_bufs: None, // initialized lazily on first call
                });
            }
            Ok(())
        })?;

        // ---- Lazy-init decode buffer pool (first greedy call only) ----
        // Pre-allocates fixed-shape buffers reused every decode token:
        //   embed_buf, ffn_input_buf, ffn_residual_buf, norm_out_buf,
        //   argmax_index, argmax_value, argmax_params, norm_params.
        // Eliminates ~80 Metal newBuffer calls per token (~1ms CPU overhead).
        GPU_CACHE.with(|cell| -> Result<()> {
            let mut cache = cell.borrow_mut();
            let c = cache.as_mut().unwrap();
            if c.decode_bufs.is_none() {
                let h = cfg.hidden_size as usize;
                let vocab_size = cfg.vocab_size as u32;
                let n_layers = self.layers.len();
                let alloc4 =
                    |dev: &MlxDevice, elem: usize, shape: Vec<usize>| -> Result<MlxBuffer> {
                        dev.alloc_buffer(elem * 4, DType::F32, shape)
                            .map_err(|e| anyhow!("alloc decode buf: {e}"))
                    };
                // Embedding scratch: CPU gather writes here each decode token.
                let embed_buf = alloc4(&c.device, h, vec![1, h])?;
                // Per-layer scratch: one (ffn_input, ffn_residual) pair per layer.
                let mut layer_scratch = Vec::with_capacity(n_layers);
                for _ in 0..n_layers {
                    let fi = alloc4(&c.device, h, vec![1, h])?;
                    let fr = alloc4(&c.device, h, vec![1, h])?;
                    layer_scratch.push((fi, fr));
                }
                let norm_out_buf = alloc4(&c.device, h, vec![1, h])?;
                let argmax_index_buf = c
                    .device
                    .alloc_buffer(4, DType::U32, vec![1])
                    .map_err(|e| anyhow!("alloc argmax_index: {e}"))?;
                let argmax_value_buf = c
                    .device
                    .alloc_buffer(4, DType::F32, vec![1])
                    .map_err(|e| anyhow!("alloc argmax_value: {e}"))?;
                let mut argmax_params_buf = c
                    .device
                    .alloc_buffer(4, DType::U32, vec![1])
                    .map_err(|e| anyhow!("alloc argmax_params: {e}"))?;
                argmax_params_buf
                    .as_mut_slice::<u32>()
                    .map_err(|e| anyhow!("{e}"))?[0] = vocab_size;
                let mut norm_params_buf = c
                    .device
                    .alloc_buffer(8, DType::F32, vec![2])
                    .map_err(|e| anyhow!("alloc norm_params: {e}"))?;
                {
                    let s = norm_params_buf
                        .as_mut_slice::<f32>()
                        .map_err(|e| anyhow!("{e}"))?;
                    s[0] = cfg.rms_norm_eps;
                    s[1] = cfg.hidden_size as f32;
                }
                // Logits scratch: pre-allocate once to avoid ~600KB newBuffer per decode token.
                let logits_buf =
                    alloc4(&c.device, vocab_size as usize, vec![1, vocab_size as usize])?;
                c.decode_bufs = Some(DecodeBuffers {
                    embed_buf,
                    layer_scratch,
                    norm_out_buf,
                    argmax_index_buf,
                    argmax_value_buf,
                    argmax_params_buf,
                    norm_params_buf,
                    logits_buf,
                });
            }
            Ok(())
        })?;

        let (
            pos_buf,
            layer_weights_gpu,
            device_ref,
            registry_ref,
            output_head_ref,
            decode_bufs_ref,
        ) = {
            GPU_CACHE.with(|cell| -> Result<_> {
                let cache = cell.borrow();
                let c = cache.as_ref().unwrap();
                // ADR-015 iter14: scratch-lift — `pos_buf` is greedy-decode
                // per-call positions; it is fed into RoPE in every layer
                // and dropped at function exit.  The greedy path issues
                // `reset_decode_pool` at function TOP only (no per-layer
                // reset like prefill's), so a pooled allocation here
                // survives the entire forward pass and is recycled by the
                // next greedy call's top-of-function reset.  Per the
                // unretained-refs caller contract at
                // `mlx-native/src/encoder.rs:419-444`, the pool's `in_use`
                // ARC clone provides the lifecycle anchor needed when
                // `MLX_UNRETAINED_REFS=1`.
                let pos_buf = {
                    let byte_len = positions_flat.len() * 4;
                    let mut buf = super::decode_pool::pooled_alloc_buffer(
                        &c.device,
                        byte_len,
                        DType::I32,
                        vec![positions_flat.len()],
                    )
                    .map_err(|e| anyhow!("alloc positions (pooled): {e}"))?;
                    buf.as_mut_slice::<i32>()
                        .map_err(|e| anyhow!("positions mut_slice: {e}"))?
                        .copy_from_slice(positions_flat);
                    buf
                };
                let device_ptr = &c.device as *const MlxDevice;
                let registry_ptr = &c.registry as *const KernelRegistry as *mut KernelRegistry;
                let weights_ptr = &c.layer_weights as *const Vec<LayerWeightsGpu>;
                let head_ptr = &c.output_head as *const OutputHeadGpu;
                let bufs_ptr =
                    c.decode_bufs.as_ref().unwrap() as *const DecodeBuffers as *mut DecodeBuffers;
                Ok((
                    pos_buf,
                    weights_ptr,
                    device_ptr,
                    registry_ptr,
                    head_ptr,
                    bufs_ptr,
                ))
            })?
        };
        let device = unsafe { &*device_ref };
        kv_cache.bind_fa_producer(device)?;
        kv_cache.ensure_fa_append(slot_id, tokens.len(), false)?;
        let mut registry = unsafe { &mut *registry_ref };
        let layer_weights_gpu = unsafe { &*layer_weights_gpu };
        let output_head = unsafe { &*output_head_ref };
        let decode_bufs = unsafe { &*decode_bufs_ref };

        // ---- Embedding (reused-output path) ----
        // Gather the exact native row into the pre-allocated decode buffer.
        // SAFETY: decode_bufs_ref points into the thread-local GPU_CACHE which
        // is valid for the duration of this call. We hold exclusive access to
        // embed_buf here (no other reference exists during the embedding step).
        let mut hidden = {
            let embed_buf_mut = unsafe { &mut (*decode_bufs_ref).embed_buf };
            embed_tokens_gpu_into(
                tokens,
                &self.token_embd,
                self.token_embd_native.as_ref(),
                cfg.vocab_size,
                h,
                device,
                &mut registry,
                embed_buf_mut,
            )
            .context("embed exact row into greedy buffer")?;
            decode_bufs.embed_buf.clone()
        };

        // ADR-015 iter61a-3: per-op bisection dump (HF2Q_DUMP_LAYER env gate).
        let bisect_step = if super::dump_bisect::is_enabled() {
            super::dump_bisect::next_step()
        } else {
            0
        };
        super::dump_bisect::dump(
            bisect_step,
            None,
            "embed",
            &hidden,
            &[seq_len as usize, h as usize],
            &device,
        );

        // ---- ADR-015 P3 Stage 1: HF2Q_LEGACY_PER_LAYER_CB env-gate ----
        //
        // When set to "1", takes the legacy per-helper-commit path
        // verbatim (each FullAttn / DeltaNet helper opens + commits its
        // own encoder; output head uses 3 encoders).  This is the
        // 7-day soak fallback for the Stage 1 single-CB rewrite; if no
        // regressions surface on dwq46 production after 2026-05-05 it is
        // removed in iter11+ (ADR-015 P8).
        //
        // When unset (default), takes the new single-CB path: ONE encoder
        // shared across {attn, fused_residual_norm, MoE/Dense FFN} per
        // layer for the MoeQ + DenseQ fused arms, plus ONE encoder for
        // the output head (norm + lm_head + argmax with intra-CB
        // barriers, single terminal commit_and_wait_labeled).
        //
        // Legacy non-fused arms (Dense F32, F32-MoE) keep their original
        // 2-encoder structure regardless of this env gate — they are not
        // on the dwq46 production hot path and Stage 1 does not refactor
        // them.
        let legacy_per_layer_cb = std::env::var_os("HF2Q_LEGACY_PER_LAYER_CB")
            .map(|v| v == "1")
            .unwrap_or(false);

        // ---- ADR-015 iter17: partial-chain MoE-FFN encoder ----
        //
        // HF2Q_PARTIAL_CHAIN_N controls how many consecutive single-cb-eligible
        // decode layers share ONE Metal command buffer (vs 1 CB/layer baseline).
        //
        //   unset / 0 / 1 → baseline (40 CBs/token on apex dwq46, the iter11
        //                   single-cb-per-layer path that gives 0.9342×).
        //   N ≥ 2         → group N consecutive layers per CB (40/N CBs).
        //                   Cross-layer RAW barrier (FFN-out → next layer's
        //                   attn input) preserved via enc.memory_barrier()
        //                   between layers within a group; commit fires at
        //                   the end of each group.
        //
        // Hypothesis (iter17): per-CB fixed cost (residency-set commit,
        // pipeline-state binds, completion-handler ARC) compounds 40× per
        // token; reducing CB count to ~5-10 via N=4 or N=8 should recover
        // proportional wall iff async-overlap is preserved between groups
        // (still ≥2 in-flight CBs).  iter10 (full chain N=∞ with output
        // head also chained) regressed -7.8pp; iter17 narrows to MoE-FFN
        // encoder grouping only and tests the non-monotonic recovery
        // surface (iter10 lower bound 0.8676×, iter11 baseline 0.9342×).
        //
        // Eligibility: a chain group must be homogeneous (all layers in the
        // group are single_cb_eligible).  On non-eligible layers the chain
        // commits early and resumes at the next eligible layer.  For dwq46
        // (40 layers, all MoeQ) and 27B-dwq46 (64 DenseQ) groups are uniform.
        //
        // ---- ADR-015 iter30: per-quant-class chain_n default ----
        //
        // iter26 N-curve (5-trial cold-SoC, NGEN=256, async-mode wall) +
        // iter27 per-CB GPU TS verification + iter29 capture-side wall on
        // CPU-side ObjC-bridge attribution converge on a per-(arch,
        // quant-class) lookup table:
        //
        //   | arch  | quant     | best cn | iter26 Δpp |
        //   |-------|-----------|--------:|-----------:|
        //   | dense | Q4_K_*    |       4 |     +3.91  | 27B-DWQ46
        //   | MoE   | Q4_K_*    |       2 |     +1.27  | 35B-DWQ46
        //   | MoE   | Q5_K_*/Q6_K |     1 |     -3.47  | 35B-apex (cn≥2 regressed)
        //   | (any other path)  |       1 |       n/a  | safe fallback
        //
        // Gemma is on a different forward path (qwen35::forward_gpu_greedy
        // is not invoked); its `Defect B` -16.25pp gap is iter31+ territory.
        //
        // HF2Q_PARTIAL_CHAIN_N env override remains AUTHORITATIVE — user can
        // set 1 to opt out of the autodefault, or any N≥2 to override the
        // shipped lookup-table value.  HF2Q_PARTIAL_CHAIN_LEGACY=1 forces
        // cn=1 always (forensic A/B per iter17 sunset pattern).
        let force_legacy_chain = std::env::var_os("HF2Q_PARTIAL_CHAIN_LEGACY")
            .map(|v| v == "1")
            .unwrap_or(false);
        let chain_n: usize = if force_legacy_chain {
            1
        } else {
            match std::env::var("HF2Q_PARTIAL_CHAIN_N")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n >= 1)
            {
                Some(n) => n,
                None => default_chain_n(cfg, layer_weights_gpu),
            }
        };
        let glp_writer_site = self.glp.as_ref().is_some_and(|glp| glp.steers_ffn_output());
        let partial_chain_enabled = chain_n > 1 && !legacy_per_layer_cb;

        // Persistent partial-chain encoder.  None when partial_chain_enabled
        // is false OR between groups (committed at group end, reopened at
        // next group start).  Lives across the per-layer loop scope.
        //
        // Error-path note (codex iter17 review F): if `?` exits the layer body
        // mid-group (after CPU-side `slot.swap_*()` has run but before the
        // chain encoder commits), `chain_enc` Drop calls only `end_active_encoder`
        // and the CB is discarded uncommitted.  Layer N's swap is now CPU-state-
        // advanced but GPU-state-unchanged, so the kv_cache is in an inconsistent
        // intermediate state.  However, on `?` propagation, the caller
        // (`serve::generate`) returns the error to the user and `kv_cache` is
        // dropped at the call frame's end — the inconsistent state never
        // reaches a subsequent decode token.  This is the same fail-and-discard
        // contract pre-iter17 had (single-cb-per-layer pattern is the same:
        // swap → `?`-able FFN dispatch → commit; an error after swap leaves
        // kv_cache inconsistent until it falls out of scope).  iter17 chain mode
        // grows the swap-to-commit window from 1 layer to N layers; for the
        // shipping default N=2 the window grows by 2× (from ~1 layer to ~2
        // layers) — same order of magnitude.  For N≥4 the window grows
        // proportionally; iter17 does not ship N≥4 by default.
        let mut chain_enc: Option<mlx_native::CommandEncoder> = None;

        // ---- Per-layer forward pass (identical to forward_gpu) ----
        let decode_profile = std::env::var("HF2Q_DECODE_PROFILE").is_ok();
        let cb_start = if decode_profile {
            mlx_native::cmd_buf_count()
        } else {
            0
        };
        let disp_start = if decode_profile {
            mlx_native::dispatch_count()
        } else {
            0
        };
        let mut total_linear_attn_us = 0u64;
        let mut total_full_attn_us = 0u64;
        let mut total_ffn_us = 0u64;
        let n_layers = layer_weights_gpu.len();
        for (layer_idx, layer_gpu) in layer_weights_gpu.iter().enumerate() {
            let layer_cpu = &self.layers[layer_idx];
            // ADR-015 iter61a-3: thread-local tag for within-layer dump call sites.
            super::dump_bisect::set_current_layer(bisect_step, layer_idx);
            let post_norm_w = match layer_gpu {
                LayerWeightsGpu::FullAttn { attn, .. } => &attn.post_attn_norm,
                LayerWeightsGpu::LinearAttn { attn, .. } => &attn.post_attn_norm,
            };
            let (ffn_input_buf_ref, ffn_residual_buf_ref) = &decode_bufs.layer_scratch[layer_idx];
            let ffn_weights_gpu = match layer_gpu {
                LayerWeightsGpu::FullAttn { ffn, .. } => ffn,
                LayerWeightsGpu::LinearAttn { ffn, .. } => ffn,
            };

            // ---- ADR-015 P3 Stage 1: single-CB layer eligibility ----
            //
            // The new path opens ONE encoder spanning {attn → fused_res_norm →
            // MoE/Dense FFN} for a single layer.  Eligibility:
            //   - !legacy_per_layer_cb (env gate off)
            //   - FFN arm is MoeQ or DenseQ (the pre-existing fused-CB arms;
            //     legacy F32-Dense / F32-MoE arms keep their original 2-encoder
            //     structure since they are not on the dwq46 production path
            //     and Stage 1 is decode-only).
            //   - For FullAttn layers: head_dim % 32 == 0 (SIMD path required
            //     by `apply_sdpa_with_kv_cache_decode_into` / `dispatch_sdpa_decode`).
            //     Production qwen3.6 uses head_dim=256 so this is always
            //     satisfied; the gate is a safety net.
            let single_cb_eligible_ffn = matches!(
                ffn_weights_gpu,
                FfnWeightsGpu::MoeQ(_) | FfnWeightsGpu::DenseQ(_)
            );
            let single_cb_eligible_attn = match layer_gpu {
                LayerWeightsGpu::FullAttn { .. } => {
                    let shape = FullAttnShape::from_config(cfg);
                    shape.head_dim % 32 == 0
                }
                LayerWeightsGpu::LinearAttn { .. } => true,
            };
            let use_single_cb_layer =
                !legacy_per_layer_cb && single_cb_eligible_ffn && single_cb_eligible_attn;

            let t_attn_start = if decode_profile {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let t_ffn_start;

            // Steering at the FFN output needs that output without the residual.
            let mut steered = self.glp.is_none();
            let fold_residual: Option<&MlxBuffer> = if glp_writer_site {
                None
            } else {
                Some(ffn_residual_buf_ref)
            };
            let ffn_out = if use_single_cb_layer {
                // ---- SINGLE-CB PATH: one encoder for attn + fused_res_norm + FFN ----
                //
                // This collapses, for FullAttn layers: 3 attn CBs (ops1-4 +
                // sdpa_kv + ops6-7) + 1 FFN CB → 1 CB total (saves 3).
                // For DeltaNet layers: 1 attn CB + 1 FFN CB → 1 CB total
                // (saves 1).  Result on dwq46 (10 FullAttn + 30 DeltaNet
                // layers): 30 + 30 + 40 - 40 = 60 CBs eliminated layer-side,
                // plus 2 from the output head (S1) = 62 total saved per
                // token, leaving 41 CBs (40 fused-layer + 1 output head).
                //
                // ADR-015 iter17: when partial_chain_enabled (HF2Q_PARTIAL_CHAIN_N>1),
                // group `chain_n` consecutive single-cb-eligible layers into ONE
                // command buffer.  The encoder lives in `chain_enc`; opened at
                // group start (chain_enc=None and this layer is eligible),
                // committed at group end (last layer in group OR final layer)
                // with a label `layer.partial_chain.group_NxK` for xctrace
                // attribution.  Within a group, cross-layer RAW (FFN-out →
                // next layer's attn input) is enforced via memory_barrier()
                // at the per-layer commit site below.
                //
                // Open the chain encoder lazily at group start.  When
                // partial_chain_enabled is false this branch never fires;
                // the per-layer device.command_encoder() path below runs.
                if partial_chain_enabled && chain_enc.is_none() {
                    chain_enc = Some(device.command_encoder().map(crate::inference::native_observation::encoder).with_context(|| {
                        format!("enc partial-chain group-start layer {layer_idx}")
                    })?);
                }
                // Per-layer fallback encoder (only allocated when NOT in chain mode).
                let mut owned_enc: Option<mlx_native::CommandEncoder> = if partial_chain_enabled {
                    None
                } else {
                    Some(
                        device
                            .command_encoder().map(crate::inference::native_observation::encoder)
                            .with_context(|| format!("enc single-cb layer {layer_idx}"))?,
                    )
                };
                // Borrow whichever encoder is active for this layer.
                let enc: &mut mlx_native::CommandEncoder = if partial_chain_enabled {
                    chain_enc
                        .as_mut()
                        .expect("chain_enc opened above when partial_chain_enabled")
                } else {
                    owned_enc
                        .as_mut()
                        .expect("owned_enc opened above when !partial_chain_enabled")
                };

                // ── Attention into shared `enc` ────────────────────────
                let attn_out = match layer_gpu {
                    LayerWeightsGpu::FullAttn { attn, .. } => {
                        let shape = FullAttnShape::from_config(cfg);
                        let full_attn_rank = match kv_cache.slot_index_for_layer(layer_idx as u32) {
                            Some(super::kv_cache::LayerSlot::Full(rank)) => rank as usize,
                            other => {
                                return Err(anyhow!(
                                    "layer {layer_idx}: expected FullAttn slot, got {:?}",
                                    other
                                ))
                            }
                        };
                        let max_seq = kv_cache.full_attn_capacity();
                        let slot = &mut kv_cache.full_attn[full_attn_rank];
                        apply_gated_attn_layer_decode_into(
                            enc,
                            &device,
                            &mut registry,
                            &hidden,
                            &pos_buf,
                            attn,
                            slot,
                            max_seq,
                            seq_len,
                            shape.hidden_size,
                            shape.n_head,
                            shape.n_kv,
                            shape.head_dim,
                            shape.rotary_dim,
                            shape.rope_theta,
                            shape.mrope_section,
                            shape.rms_norm_eps,
                            // ADR-040 Phase B4d (2026-05-30, this iter)
                            // — greedy decode-entry FA dispatch now
                            // routes through `slot_id` (was hard-coded
                            // SlotId(0) per B4a-cont/B4b deferral).
                            // `SlotId(0)` is byte-identical to pre-B4d
                            // (pinned by H168); `SlotId(N>0)` rebases
                            // the per-layer K/V slot via the
                            // B4a-cont's `slice_view` discipline at
                            // `gpu_full_attn.rs::slot_k_v_region_for_full_attn`.
                            slot_id,
                        )
                        .with_context(|| format!("full_attn single-cb layer {layer_idx}"))?
                    }
                    LayerWeightsGpu::LinearAttn { attn, .. } => {
                        let shape = DeltaNetLayerShape::from_config(cfg);
                        let km1 = (cfg.linear_conv_kernel_dim.saturating_sub(1).max(1)) as usize;
                        let qkv_channels = shape.qkv_channels() as usize;
                        let rec_size = (cfg.linear_key_head_dim
                            * cfg.linear_value_head_dim
                            * cfg.linear_num_value_heads)
                            as usize;

                        let linear_slot_idx = match kv_cache.slot_index_for_layer(layer_idx as u32)
                        {
                            Some(super::kv_cache::LayerSlot::Linear(rank)) => rank as usize,
                            _ => usize::MAX,
                        };

                        let zero_conv_in: MlxBuffer;
                        let zero_conv_out: MlxBuffer;
                        let zero_rec_buf_in: MlxBuffer;
                        let zero_rec_buf_out: MlxBuffer;
                        let (conv_in_ref, conv_out_ref, state_in_ref, state_out_ref): (
                            &MlxBuffer,
                            &MlxBuffer,
                            &MlxBuffer,
                            &MlxBuffer,
                        ) = if linear_slot_idx != usize::MAX {
                            let slot = &kv_cache.linear_attn[linear_slot_idx];
                            // ADR-040 M-QWEN: parity-aware per-slot
                            // (current, scratch) selection — the named
                            // fields are NOT necessarily "current" for
                            // this slot.
                            let (conv_cur, conv_scr) = slot.conv_bufs_for_slot(slot_id);
                            let (rec_cur, rec_scr) = slot.recurrent_bufs_for_slot(slot_id);
                            (conv_cur, conv_scr, rec_cur, rec_scr)
                        } else {
                            let zero_conv_cpu = vec![0.0f32; km1 * qkv_channels];
                            let zero_rec_cpu = vec![0.0f32; rec_size];
                            zero_conv_in = upload_f32(&zero_conv_cpu, &device)
                                .context("alloc zero conv state_in")?;
                            zero_conv_out = upload_f32(&zero_conv_cpu, &device)
                                .context("alloc zero conv state_out")?;
                            zero_rec_buf_in = upload_f32(&zero_rec_cpu, &device)
                                .context("alloc zero recurrent state_in")?;
                            zero_rec_buf_out = upload_f32(&zero_rec_cpu, &device)
                                .context("alloc zero recurrent state_out")?;
                            (
                                &zero_conv_in,
                                &zero_conv_out,
                                &zero_rec_buf_in,
                                &zero_rec_buf_out,
                            )
                        };
                        let out = build_delta_net_layer_decode_into(
                            enc,
                            &device,
                            &mut registry,
                            &hidden,
                            attn,
                            conv_in_ref,
                            conv_out_ref,
                            state_in_ref,
                            state_out_ref,
                            seq_len,
                            shape.hidden_size,
                            shape.n_k_heads,
                            shape.n_v_heads,
                            shape.d_k,
                            shape.d_v,
                            shape.conv_kernel,
                            shape.rms_norm_eps,
                            // ADR-040 Phase B4d (2026-05-30, this iter)
                            // — greedy decode-entry DN dispatch now
                            // routes through `slot_id` (was hard-coded
                            // SlotId(0) per A2b-cont/B4d deferral).
                            // `SlotId(0)` is byte-identical to pre-B4d
                            // via A2b-cont's `narrow_la_ping_pong_to_slot`
                            // helper (zero-copy `slice_view` at
                            // offset 0 for slot 0); `SlotId(N>0)`
                            // rebases the recurrent + conv_state
                            // regions to slot N's per-slot byte offset.
                            slot_id,
                        )
                        .with_context(|| format!("delta_net single-cb layer {layer_idx}"))?;

                        if linear_slot_idx != usize::MAX {
                            let slot = &mut kv_cache.linear_attn[linear_slot_idx];
                            // ADR-040 M-QWEN: per-slot parity flip (was a whole-buffer swap

                            // that corrupted every OTHER active slot at N>=2 concurrent).

                            slot.swap_for_slot(slot_id);
                        }
                        out
                    }
                };

                if let Some(t) = t_attn_start {
                    let us = t.elapsed().as_micros() as u64;
                    match layer_gpu {
                        LayerWeightsGpu::LinearAttn { .. } => total_linear_attn_us += us,
                        LayerWeightsGpu::FullAttn { .. } => total_full_attn_us += us,
                    }
                }

                // INTER-STAGE BARRIER (NEW): attn_out → fused_residual_norm.
                // The fused norm reads `attn_out` written by attention above.
                // Replaces the legacy CB boundary between FullAttn ops6-7
                // (gpu_full_attn.rs:1596) / DeltaNet op9 (gpu_delta_net.rs:1409)
                // and the MoeQ/DenseQ encoder open at forward_gpu.rs:1727/:1765.
                enc.memory_barrier();

                t_ffn_start = if decode_profile {
                    Some(std::time::Instant::now())
                } else {
                    None
                };

                // ── Fused residual + post-norm + FFN into shared `enc` ──
                let out = match ffn_weights_gpu {
                    FfnWeightsGpu::MoeQ(w_gpu) => {
                        let moe = cfg.moe.as_ref().ok_or_else(|| {
                            anyhow!("MoE FFN missing moe config greedy (layer {layer_idx})")
                        })?;
                        let shape = MoeFfnShape {
                            hidden_size: h,
                            num_experts: moe.num_experts,
                            num_experts_per_tok: moe.num_experts_per_tok,
                            moe_intermediate_size: moe.moe_intermediate_size,
                            shared_intermediate_size: moe.shared_expert_intermediate_size,
                        };
                        dispatch_fused_residual_norm_f32(
                            enc,
                            &mut registry,
                            device.metal_device(),
                            &hidden,
                            &attn_out,
                            post_norm_w,
                            ffn_input_buf_ref,
                            Some(ffn_residual_buf_ref),
                            seq_len,
                            h,
                            eps,
                        )
                        .with_context(|| {
                            format!(
                                "dispatch_fused_residual_norm_f32 single-cb MoeQ layer {layer_idx}"
                            )
                        })?;
                        // Existing intra-encoder barrier (preserved verbatim
                        // from legacy MoeQ arm at forward_gpu.rs:1743).
                        enc.memory_barrier();
                        let out = build_moe_ffn_layer_gpu_q_into(
                            enc,
                            &device,
                            &mut registry,
                            ffn_input_buf_ref,
                            w_gpu,
                            shape,
                            fold_residual,
                            layer_idx,
                        )
                        .with_context(|| format!("moe_ffn_q_into single-cb layer {layer_idx}"))?;
                        out
                    }
                    FfnWeightsGpu::DenseQ(w) => {
                        dispatch_fused_residual_norm_f32(
                            enc,
                            &mut registry,
                            device.metal_device(),
                            &hidden,
                            &attn_out,
                            post_norm_w,
                            ffn_input_buf_ref,
                            Some(ffn_residual_buf_ref),
                            seq_len,
                            h,
                            eps,
                        )
                        .with_context(|| format!("dispatch_fused_residual_norm_f32 single-cb DenseQ layer {layer_idx}"))?;
                        // Existing intra-encoder barrier (preserved verbatim
                        // from legacy DenseQ arm at forward_gpu.rs:1781).
                        enc.memory_barrier();
                        let out = build_dense_ffn_layer_gpu_q_into(
                            enc,
                            &device,
                            &mut registry,
                            ffn_input_buf_ref,
                            w,
                            fold_residual,
                        )
                        .with_context(|| format!("dense_ffn_q_into single-cb layer {layer_idx}"))?;
                        out
                    }
                    _ => unreachable!(
                        "single-cb path eligibility check filtered to MoeQ/DenseQ only"
                    ),
                };
                self.steer_layer(
                    enc,
                    &device,
                    &mut registry,
                    layer_idx,
                    &out,
                    glp_writer_site.then_some(ffn_residual_buf_ref),
                    seq_len,
                    h,
                )?;
                steered = true;

                // ---- ADR-015 iter17: group commit / barrier policy ----
                //
                // After the layer body has dispatched (attn → fused_norm → FFN
                // with residual fold), decide whether to:
                //   (a) commit the chain encoder (group end OR per-layer mode), OR
                //   (b) issue a cross-layer memory_barrier() and keep the chain
                //       encoder alive for the next layer.
                //
                // Cross-layer RAW: layer N's `out` (= ffn_residual_buf_ref +
                // FFN result, returned as `out`) is read by layer N+1's attn
                // input (`hidden = ffn_out` at the end of this loop iteration).
                // Within a single command buffer, GPU-side dispatches are not
                // ordered without an explicit barrier — same iter10-Claude-
                // variant correctness invariant.
                //
                // Label naming: `layer.attn_moe_ffn` / `layer.attn_dense_ffn`
                // preserved when N=1 (legacy single-cb-per-layer path).
                // When N>1, label encodes both the FFN family and group index
                // via `layer.partial_chain_n{N}.{family}.g{group_idx}` so
                // xctrace MST attribution can bucket by group size.
                let ffn_family_label: &str = match ffn_weights_gpu {
                    FfnWeightsGpu::MoeQ(_) => "moe_ffn",
                    FfnWeightsGpu::DenseQ(_) => "dense_ffn",
                    _ => unreachable!("filtered above"),
                };
                if partial_chain_enabled {
                    // Group-end policy: last layer in group OR final layer.
                    // Group boundary = (layer_idx + 1) % chain_n == 0.
                    let group_idx = layer_idx / chain_n;
                    let last_in_group = (layer_idx + 1) % chain_n == 0;
                    let last_layer = layer_idx + 1 == n_layers;
                    if last_in_group || last_layer {
                        // Drop the &mut borrow before consuming chain_enc.
                        let _ = enc;
                        let label = format!(
                            "layer.partial_chain_n{}.{}.g{}",
                            chain_n, ffn_family_label, group_idx
                        );
                        let mut submitted = chain_enc
                            .take()
                            .expect("chain_enc opened above when partial_chain_enabled");
                        submitted.commit_labeled(&label);
                    } else {
                        // Mid-group: cross-layer RAW barrier.
                        // GPU produces ffn_out in layer N's FFN; layer N+1's
                        // attn reads it via `hidden`.  Barrier guarantees
                        // the producer's writes are visible to the consumer
                        // within the same MTLCommandBuffer.
                        enc.memory_barrier();
                    }
                } else {
                    // Per-layer commit (baseline N=1 behavior, byte-equivalent
                    // to pre-iter17 path).
                    let label = match ffn_weights_gpu {
                        FfnWeightsGpu::MoeQ(_) => "layer.attn_moe_ffn",
                        FfnWeightsGpu::DenseQ(_) => "layer.attn_dense_ffn",
                        _ => unreachable!("filtered above"),
                    };
                    // Drop the &mut borrow before consuming owned_enc.
                    let _ = enc;
                    let mut submitted = owned_enc
                        .take()
                        .expect("owned_enc opened above when !partial_chain_enabled");
                    submitted.commit_labeled(label);
                }
                out
            } else {
                // ---- LEGACY PATH: per-helper-commit encoders ----
                //
                // Verbatim pre-Stage-1 structure: each FullAttn / DeltaNet
                // helper opens + commits its own encoder, then the FFN
                // helper opens + commits its own encoder.  Activated by
                // HF2Q_LEGACY_PER_LAYER_CB=1 OR by non-MoeQ/non-DenseQ FFN
                // arms (Dense F32, F32-MoE — non-production paths).
                //
                // ADR-015 iter17: if a partial-chain encoder is open from a
                // previous eligible layer, commit it before opening any
                // legacy per-helper encoder so the GPU FIFO orders the
                // chain's writes ahead of the legacy reads.  This only
                // matters on hypothetical mixed-eligibility models; uniform
                // dwq46 (40 MoeQ) / 27B-dwq46 (64 DenseQ) production paths
                // always take the single-cb arm.
                if let Some(mut c) = chain_enc.take() {
                    c.commit_labeled("layer.partial_chain.flush_before_legacy");
                }
                let attn_out = match layer_gpu {
                    LayerWeightsGpu::FullAttn { attn, .. } => {
                        let shape = FullAttnShape::from_config(cfg);
                        let full_attn_rank = match kv_cache.slot_index_for_layer(layer_idx as u32) {
                            Some(super::kv_cache::LayerSlot::Full(rank)) => rank as usize,
                            other => {
                                return Err(anyhow!(
                                    "layer {layer_idx}: expected FullAttn slot, got {:?}",
                                    other
                                ))
                            }
                        };
                        let max_seq = kv_cache.full_attn_capacity();
                        let slot = &mut kv_cache.full_attn[full_attn_rank];
                        build_gated_attn_layer(
                            &device,
                            &mut registry,
                            &hidden,
                            &pos_buf,
                            attn,
                            Some(slot),
                            max_seq,
                            seq_len,
                            shape.hidden_size,
                            shape.n_head,
                            shape.n_kv,
                            shape.head_dim,
                            shape.rotary_dim,
                            shape.rope_theta,
                            shape.mrope_section,
                            shape.rms_norm_eps,
                            None,
                            None,
                            // iter92: decode path doesn't need K-batch
                            // hold-vec (per-token GPU sync; no in-flight CB
                            // spans the function-return boundary).
                            None,
                            // iter91: forward_gpu_greedy is the decode path
                            // (seq_len == 1) and never engages the multi-layer
                            // borrowed-session chain.  Pass None to take the
                            // Plain CommandEncoder shape — byte-identical to
                            // pre-iter91 behavior.
                            None,
                            // ADR-040 Phase B4d (2026-05-30, this iter)
                            // — greedy legacy-FA dispatch now routes
                            // through `slot_id` (was hard-coded
                            // SlotId(0) per B4a-cont/B4d deferral).
                            // Same `slice_view` discipline as the
                            // single-CB FA path at :5302.
                            slot_id,
                        )
                        .with_context(|| format!("full_attn legacy greedy layer {layer_idx}"))?
                    }
                    LayerWeightsGpu::LinearAttn { attn, .. } => {
                        let shape = DeltaNetLayerShape::from_config(cfg);
                        let km1 = (cfg.linear_conv_kernel_dim.saturating_sub(1).max(1)) as usize;
                        let qkv_channels = shape.qkv_channels() as usize;
                        let rec_size = (cfg.linear_key_head_dim
                            * cfg.linear_value_head_dim
                            * cfg.linear_num_value_heads)
                            as usize;

                        let linear_slot_idx = match kv_cache.slot_index_for_layer(layer_idx as u32)
                        {
                            Some(super::kv_cache::LayerSlot::Linear(rank)) => rank as usize,
                            _ => usize::MAX,
                        };

                        let zero_conv_in: MlxBuffer;
                        let zero_conv_out: MlxBuffer;
                        let zero_rec_buf_in: MlxBuffer;
                        let zero_rec_buf_out: MlxBuffer;
                        let (conv_in_ref, conv_out_ref, state_in_ref, state_out_ref): (
                            &MlxBuffer,
                            &MlxBuffer,
                            &MlxBuffer,
                            &MlxBuffer,
                        ) = if linear_slot_idx != usize::MAX {
                            let slot = &kv_cache.linear_attn[linear_slot_idx];
                            // ADR-040 M-QWEN: parity-aware per-slot
                            // (current, scratch) selection — the named
                            // fields are NOT necessarily "current" for
                            // this slot.
                            let (conv_cur, conv_scr) = slot.conv_bufs_for_slot(slot_id);
                            let (rec_cur, rec_scr) = slot.recurrent_bufs_for_slot(slot_id);
                            (conv_cur, conv_scr, rec_cur, rec_scr)
                        } else {
                            let zero_conv_cpu = vec![0.0f32; km1 * qkv_channels];
                            let zero_rec_cpu = vec![0.0f32; rec_size];
                            zero_conv_in = upload_f32(&zero_conv_cpu, &device)
                                .context("alloc zero conv state_in")?;
                            zero_conv_out = upload_f32(&zero_conv_cpu, &device)
                                .context("alloc zero conv state_out")?;
                            zero_rec_buf_in = upload_f32(&zero_rec_cpu, &device)
                                .context("alloc zero recurrent state_in")?;
                            zero_rec_buf_out = upload_f32(&zero_rec_cpu, &device)
                                .context("alloc zero recurrent state_out")?;
                            (
                                &zero_conv_in,
                                &zero_conv_out,
                                &zero_rec_buf_in,
                                &zero_rec_buf_out,
                            )
                        };
                        // ADR-034 task #90 Step 3+4c — same capture wire
                        // as the main decode path above.
                        let (state_capture_view, conv_capture_view): (
                            Option<MlxBuffer>,
                            Option<MlxBuffer>,
                        ) = if linear_slot_idx != usize::MAX && kv_cache.la_capture_active() {
                            let slot = &kv_cache.linear_attn[linear_slot_idx];
                            (
                                slot.capture_states.clone(),
                                slot.conv_capture_states.clone(),
                            )
                        } else {
                            (None, None)
                        };
                        let state_capture_ref = state_capture_view.as_ref();
                        let conv_capture_ref = conv_capture_view.as_ref();
                        let out = build_delta_net_layer(
                            &device,
                            &mut registry,
                            &hidden,
                            attn,
                            conv_in_ref,
                            conv_out_ref,
                            state_in_ref,
                            state_out_ref,
                            seq_len,
                            shape.hidden_size,
                            shape.n_k_heads,
                            shape.n_v_heads,
                            shape.d_k,
                            shape.d_v,
                            shape.conv_kernel,
                            shape.rms_norm_eps,
                            state_capture_ref,
                            conv_capture_ref,
                            // ADR-040 Phase B4d (2026-05-30, this iter)
                            // — greedy legacy-DN dispatch now routes
                            // through `slot_id` (was hard-coded
                            // SlotId(0) per A2b-cont/B4d deferral).
                            // Same `narrow_la_ping_pong_to_slot`
                            // discipline as the single-CB DN path at
                            // :5380.
                            slot_id,
                        )
                        .with_context(|| format!("delta_net legacy greedy layer {layer_idx}"))?;

                        if linear_slot_idx != usize::MAX {
                            let slot = &mut kv_cache.linear_attn[linear_slot_idx];
                            // ADR-040 M-QWEN: per-slot parity flip (was a whole-buffer swap

                            // that corrupted every OTHER active slot at N>=2 concurrent).

                            slot.swap_for_slot(slot_id);
                        }
                        out
                    }
                };

                if let Some(t) = t_attn_start {
                    let us = t.elapsed().as_micros() as u64;
                    match layer_gpu {
                        LayerWeightsGpu::LinearAttn { .. } => total_linear_attn_us += us,
                        LayerWeightsGpu::FullAttn { .. } => total_full_attn_us += us,
                    }
                }

                t_ffn_start = if decode_profile {
                    Some(std::time::Instant::now())
                } else {
                    None
                };

                match ffn_weights_gpu {
                    FfnWeightsGpu::MoeQ(w_gpu) => {
                        // Fused MoE-Q path: one command buffer for fused_res_norm + entire MoE FFN.
                        let moe = cfg.moe.as_ref().ok_or_else(|| {
                            anyhow!("MoE FFN missing moe config greedy (layer {layer_idx})")
                        })?;
                        let shape = MoeFfnShape {
                            hidden_size: h,
                            num_experts: moe.num_experts,
                            num_experts_per_tok: moe.num_experts_per_tok,
                            moe_intermediate_size: moe.moe_intermediate_size,
                            shared_intermediate_size: moe.shared_expert_intermediate_size,
                        };
                        let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).with_context(|| {
                            format!("enc fused_res_norm+moeq legacy greedy layer {layer_idx}")
                        })?;
                        dispatch_fused_residual_norm_f32(
                            &mut enc,
                            &mut registry,
                            device.metal_device(),
                            &hidden,
                            &attn_out,
                            post_norm_w,
                            ffn_input_buf_ref,
                            Some(ffn_residual_buf_ref),
                            seq_len,
                            h,
                            eps,
                        )
                        .with_context(|| format!("dispatch_fused_residual_norm_f32 fused-MoeQ legacy greedy layer {layer_idx}"))?;
                        enc.memory_barrier();
                        let out = build_moe_ffn_layer_gpu_q_into(
                            &mut enc,
                            &device,
                            &mut registry,
                            ffn_input_buf_ref,
                            w_gpu,
                            shape,
                            fold_residual,
                            layer_idx,
                        )
                        .with_context(|| {
                            format!("moe_ffn_q_into fused legacy greedy layer {layer_idx}")
                        })?;
                        if seq_len == 1 {
                            enc.commit_labeled("layer.moe_ffn");
                        } else {
                            enc.commit_and_wait_labeled("layer.moe_ffn")
                                .with_context(|| {
                                    format!("commit fused-MoeQ legacy greedy layer {layer_idx}")
                                })?;
                        }
                        out
                    }
                    FfnWeightsGpu::DenseQ(w) => {
                        let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).with_context(|| {
                            format!("enc fused_res_norm+denseq legacy greedy layer {layer_idx}")
                        })?;
                        dispatch_fused_residual_norm_f32(
                            &mut enc,
                            &mut registry,
                            device.metal_device(),
                            &hidden,
                            &attn_out,
                            post_norm_w,
                            ffn_input_buf_ref,
                            Some(ffn_residual_buf_ref),
                            seq_len,
                            h,
                            eps,
                        )
                        .with_context(|| format!("dispatch_fused_residual_norm_f32 fused-DenseQ legacy greedy layer {layer_idx}"))?;
                        enc.memory_barrier();
                        let out = build_dense_ffn_layer_gpu_q_into(
                            &mut enc,
                            &device,
                            &mut registry,
                            ffn_input_buf_ref,
                            w,
                            fold_residual,
                        )
                        .with_context(|| {
                            format!("dense_ffn_q_into fused legacy greedy layer {layer_idx}")
                        })?;
                        if seq_len == 1 {
                            enc.commit_labeled("layer.dense_ffn");
                        } else {
                            enc.commit_and_wait_labeled("layer.dense_ffn")
                                .with_context(|| {
                                    format!("commit fused-DenseQ legacy greedy layer {layer_idx}")
                                })?;
                        }
                        out
                    }
                    _ => {
                        // Legacy 2-encoder path for Dense (F32) / Moe-unquantized.
                        // DenseQ + MoeQ are caught by their dedicated fused-CB
                        // arms above and never reach this fall-through.
                        // W-5b.16 sunset: the DenseQ legacy sub-arm (the only
                        // arm that fired under `HF2Q_DENSE_Q_LEGACY=1`) was
                        // removed alongside the env gate itself.
                        {
                            let mut enc = device.command_encoder().map(crate::inference::native_observation::encoder).with_context(|| {
                                format!("enc fused_res_norm greedy layer {layer_idx}")
                            })?;
                            dispatch_fused_residual_norm_f32(
                                &mut enc,
                                &mut registry,
                                device.metal_device(),
                                &hidden,
                                &attn_out,
                                post_norm_w,
                                ffn_input_buf_ref,
                                Some(ffn_residual_buf_ref),
                                seq_len,
                                h,
                                eps,
                            )
                            .with_context(|| {
                                format!("dispatch_fused_residual_norm_f32 greedy layer {layer_idx}")
                            })?;
                            enc.commit();
                        }
                        let ffn_input = ffn_input_buf_ref.clone();
                        match ffn_weights_gpu {
                            FfnWeightsGpu::Dense(w) => {
                                let m = cfg.intermediate_size.ok_or_else(|| {
                                anyhow!("dense FFN missing intermediate_size greedy (layer {layer_idx})")
                            })?;
                                let shape = DenseFfnShape {
                                    hidden_size: h,
                                    intermediate_size: m,
                                };
                                build_dense_ffn_layer_gpu(
                                    &device,
                                    &mut registry,
                                    &ffn_input,
                                    w,
                                    shape,
                                    fold_residual,
                                )
                                .with_context(|| format!("dense_ffn greedy layer {layer_idx}"))?
                            }
                            FfnWeightsGpu::Moe(w_gpu) => {
                                let moe = cfg.moe.as_ref().ok_or_else(|| {
                                    anyhow!("MoE FFN missing moe config greedy (layer {layer_idx})")
                                })?;
                                let shape = MoeFfnShape {
                                    hidden_size: h,
                                    num_experts: moe.num_experts,
                                    num_experts_per_tok: moe.num_experts_per_tok,
                                    moe_intermediate_size: moe.moe_intermediate_size,
                                    shared_intermediate_size: moe.shared_expert_intermediate_size,
                                };
                                let w_cpu = match &layer_cpu.ffn() {
                                Qwen35FfnWeights::Moe(w) => w,
                                _ => return Err(anyhow!(
                                    "layer {layer_idx} config says F32-MoE but weights are different"
                                )),
                            };
                                build_moe_ffn_layer_gpu(
                                    &device,
                                    &mut registry,
                                    &ffn_input,
                                    w_gpu,
                                    w_cpu,
                                    shape,
                                )
                                .with_context(|| format!("moe_ffn greedy layer {layer_idx}"))?
                            }
                            FfnWeightsGpu::DenseQ(_) => {
                                unreachable!("DenseQ handled in fused path above (W-5b.16 sunset)")
                            }
                            FfnWeightsGpu::MoeQ(_) => {
                                unreachable!("MoeQ handled in fused path above")
                            }
                        }
                    }
                }
            };

            if let Some(t) = t_ffn_start {
                total_ffn_us += t.elapsed().as_micros() as u64;
            }

            // --- Residual after FFN ---
            // DenseQ / Dense / MoeQ: residual already folded in (add_residual=Some).
            // F32-MoE: separate GPU add still required.
            hidden = if !steered {
                // The arms above that commit on their own: diagnostics and
                // unquantized FFNs.
                let folded = !glp_writer_site && !matches!(ffn_weights_gpu, FfnWeightsGpu::Moe(_));
                let mut enc = device
                    .command_encoder()
                    .map(crate::inference::native_observation::encoder)
                    .context("enc GLP layer")?;
                self.steer_layer(
                    &mut enc,
                    &device,
                    &mut registry,
                    layer_idx,
                    &ffn_out,
                    (!folded).then_some(ffn_residual_buf_ref),
                    seq_len,
                    h,
                )?;
                enc.commit_and_wait().context("commit GLP layer")?;
                ffn_out
            } else {
                match ffn_weights_gpu {
                    FfnWeightsGpu::MoeQ(_) | FfnWeightsGpu::Dense(_) | FfnWeightsGpu::DenseQ(_) => {
                        ffn_out
                    }
                    _ => residual_add_gpu(ffn_residual_buf_ref, &ffn_out, &device, &mut registry)
                        .with_context(|| format!("residual ffn greedy layer {layer_idx}"))?,
                }
            };

            // ADR-015 iter61a-3: per-op bisection dumps at layer end.
            // We dump (a) ffn_residual_buf_ref = post-attn-residual (= input
            // hidden + attn_out, the stable checkpoint between attn and FFN),
            // and (b) hidden = post-FFN-residual (= layer output).
            // attn_out / ffn_out are scoped inside the use_single_cb_layer
            // branch above; the stable checkpoints we capture here narrow
            // divergence to a single layer (first-pass).  Within-layer
            // narrowing is a follow-up iter using HF2Q_DUMP_LAYER=<N>.
            if super::dump_bisect::is_enabled() {
                // Defensive flush of the post-loop chain encoder happens
                // below; but per-layer commits in the !partial_chain path
                // are async (`commit_labeled`), so dump_bisect's own
                // flush_gpu() ensures the buffer is written before read.
                super::dump_bisect::dump(
                    bisect_step,
                    Some(layer_idx),
                    "ffn_residual",
                    ffn_residual_buf_ref,
                    &[seq_len as usize, h as usize],
                    &device,
                );
                super::dump_bisect::dump(
                    bisect_step,
                    Some(layer_idx),
                    "layer_out",
                    &hidden,
                    &[seq_len as usize, h as usize],
                    &device,
                );
            }
        }

        if decode_profile {
            let total_layers_us = total_linear_attn_us + total_full_attn_us + total_ffn_us;
            let cb_count = mlx_native::cmd_buf_count() - cb_start;
            let disp_count = mlx_native::dispatch_count() - disp_start;
            eprintln!(
                "[GREEDY_PROFILE] linear_attn={:.1}ms full_attn={:.1}ms ffn={:.1}ms total_layers={:.1}ms cmd_bufs={} dispatches={}",
                total_linear_attn_us as f64 / 1000.0,
                total_full_attn_us as f64 / 1000.0,
                total_ffn_us as f64 / 1000.0,
                total_layers_us as f64 / 1000.0,
                cb_count,
                disp_count,
            );
        }

        // ADR-015 iter17: defensive flush — if the partial-chain encoder is
        // still open at loop exit (should not happen given the last_layer
        // commit policy above, but Rust's drop-without-commit would silently
        // discard pending dispatches), commit it here before the output head.
        // Logged at debug level via commit_labeled so xctrace MST captures it.
        if let Some(mut c) = chain_enc.take() {
            c.commit_labeled("layer.partial_chain.flush_post_loop");
        }

        // ---- Output head: GPU argmax → 4-byte download ----
        //
        // ADR-015 P3 Stage 1 (S1): when HF2Q_LEGACY_PER_LAYER_CB=1, use
        // the legacy 3-encoder output head (norm, lm_head, argmax — each
        // its own CB).  When unset (default), the single-CB output head
        // collapses these into ONE encoder with 2 intra-CB barriers and
        // a single terminal commit_and_wait_labeled.
        let t_output_head = if decode_profile {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let token_id = if legacy_per_layer_cb {
            apply_output_head_gpu_greedy_legacy(
                &device,
                &mut registry,
                &hidden,
                &output_head,
                h,
                cfg.vocab_size,
                eps,
                &decode_bufs,
            )
            .context("apply_output_head_gpu_greedy_legacy")?
        } else {
            apply_output_head_gpu_greedy(
                &device,
                &mut registry,
                &hidden,
                &output_head,
                h,
                cfg.vocab_size,
                eps,
                &decode_bufs,
            )
            .context("apply_output_head_gpu_greedy")?
        };
        if let Some(t) = t_output_head {
            eprintln!(
                "[GREEDY_PROFILE] output_head={:.1}ms",
                t.elapsed().as_micros() as f64 / 1000.0
            );
        }

        // MLX_PROFILE_CB=1: dump per-CB GPU time table after each token.
        // Profile mode is slow because labeled async commits become syncs.
        print_and_reset_cb_profile("forward_gpu_greedy");

        pool_operation.complete()?;
        Ok(token_id)
    }

    /// Upload all per-layer weights to GPU once, returning the GPU bundle vec.
    fn upload_layer_weights_gpu(&self, device: &MlxDevice) -> Result<Vec<LayerWeightsGpu>> {
        let cfg = &self.cfg;
        let k_width = cfg.linear_conv_kernel_dim as usize;
        let qkv_channels = (2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim)
            as usize;
        // A fast-route switch the operator set that this host's GPU cannot
        // run fails the load here, with the switch and the reason.
        crate::inference::route_host::require_explicit(device)?;
        // Resolve the MoE expert switches before any upload: an invalid value
        // or combination fails the load here, not at the first decode step.
        let moe_expert_route = super::moe_batched::qwen_moe_expert_route()?;
        let mut shared_live_tile_preparation =
            if moe_expert_route == super::moe_batched::MoeExpertRoute::LiveTiles {
                Some((
                    KernelRegistry::new(),
                    device
                        .command_encoder()
                        .context("create shared live-tile preparation encoder")?,
                ))
            } else {
                None
            };

        // Layers the live-tile route runs on its fused expert stages, and
        // layers it runs stage by stage.
        let mut live_tile_layers = (0usize, 0usize);
        let mut out = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let ffn_gpu = match layer.ffn() {
                Qwen35FfnWeights::Dense(w) => FfnWeightsGpu::Dense(
                    DenseFfnWeightsGpu::from_cpu(w, device)
                        .with_context(|| format!("upload dense_ffn layer {i}"))?,
                ),
                Qwen35FfnWeights::DenseQ(w) => {
                    // Projection buffers already on Metal device (ARC retain, no data copy).
                    FfnWeightsGpu::DenseQ(DenseFfnWeightsGpuQ::from_quantized(w))
                }
                Qwen35FfnWeights::Moe(w) => FfnWeightsGpu::Moe(
                    MoeFfnWeightsGpu::from_cpu(w, device)
                        .with_context(|| format!("upload moe_ffn layer {i}"))?,
                ),
                Qwen35FfnWeights::MoeQ(w) => {
                    // Expert buffers already on Metal device; router and
                    // shared-expert weights are uploaded as BF16 or, on the
                    // batched route, retained in GGUF storage.
                    let moe_cfg = cfg
                        .moe
                        .as_ref()
                        .ok_or_else(|| anyhow!("layer {i}: MoeQ but no moe config"))?;
                    let mut moe_gpu = MoeFfnWeightsGpuQ::from_quantized(
                        w,
                        moe_cfg.num_experts,
                        moe_cfg.moe_intermediate_size,
                        cfg.hidden_size,
                        device,
                    )
                    .with_context(|| format!("upload moe_ffn_q layer {i}"))?;
                    if moe_expert_route != super::moe_batched::MoeExpertRoute::Matvec {
                        anyhow::ensure!(
                            moe_gpu.dense_storage.is_native() && moe_gpu.experts.completed().is_some(),
                            "layer {i}: staged expert route requires native shared storage and canonical completed planes"
                        );
                    }
                    if let Some((registry, encoder)) =
                        shared_live_tile_preparation.as_mut().filter(|_| moe_gpu.takes_live_tiles())
                    {
                        moe_gpu.live_tiles = Some(moe_gpu.prepare_live_tiles(
                            encoder,
                            registry,
                            device,
                            cfg.hidden_size,
                            moe_cfg.shared_expert_intermediate_size,
                        ).with_context(|| format!("prepare moe_ffn_q layer {i} shared live tiles"))?);
                    }
                    let shape = super::ffn::MoeFfnShape {
                        hidden_size: cfg.hidden_size,
                        num_experts: moe_cfg.num_experts,
                        num_experts_per_tok: moe_cfg.num_experts_per_tok,
                        moe_intermediate_size: moe_cfg.moe_intermediate_size,
                        shared_intermediate_size: moe_cfg.shared_expert_intermediate_size,
                    };
                    match super::moe_live_tiles_fused::live_tile_layer_is_fused(&moe_gpu, shape) {
                        Some(true) => live_tile_layers.0 += 1,
                        Some(false) => live_tile_layers.1 += 1,
                        None => {}
                    }
                    FfnWeightsGpu::MoeQ(moe_gpu)
                }
            };
            let layer_gpu = match layer {
                Qwen35LayerWeights::FullAttn { attn, .. } => LayerWeightsGpu::FullAttn {
                    attn: FullAttnWeightsGpu::from_cpu(attn, device)
                        .with_context(|| format!("upload full_attn layer {i}"))?,
                    ffn: ffn_gpu,
                },
                Qwen35LayerWeights::LinearAttn { attn, .. } => LayerWeightsGpu::LinearAttn {
                    attn: DeltaNetWeightsGpu::from_cpu(attn, device, k_width, qkv_channels)
                        .with_context(|| format!("upload delta_net layer {i}"))?,
                    ffn: ffn_gpu,
                },
                Qwen35LayerWeights::NativeFullAttn { attn, .. } => LayerWeightsGpu::FullAttn {
                    attn: attn.clone(),
                    ffn: ffn_gpu,
                },
                Qwen35LayerWeights::NativeLinearAttn { attn, .. } => LayerWeightsGpu::LinearAttn {
                    attn: attn.clone(),
                    ffn: ffn_gpu,
                },
            };
            out.push(layer_gpu);
        }
        if let Some((_, mut encoder)) = shared_live_tile_preparation {
            encoder
                .commit_and_wait_labeled("qwen.prepare_shared_live_tiles")
                .context("commit shared live-tile preparation")?;
        }
        if moe_expert_route == super::moe_batched::MoeExpertRoute::LiveTiles {
            tracing::info!(
                fused_layers = live_tile_layers.0,
                stage_layers = live_tile_layers.1,
                "Qwen MoE live-tile layers: fused expert stages or stage by stage"
            );
        }
        Ok(out)
    }
}

impl Qwen35Model {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tree_verify_gpu(
        &self,
        tree_tokens: &[u32],
        tree_mask: &[f32],
        tree_positions_flat: &[i32],
        prefix_len: usize,
        kv_cache: &mut HybridKvCache,
        hidden_collector: &mut crate::inference::spec_decode::eagle3::multi_layer_hidden::Eagle3HiddenCollector,
    ) -> Result<Vec<f32>> {
        if tree_tokens.is_empty() {
            return Err(anyhow!(
                "forward_tree_verify_gpu: tree_tokens must be non-empty"
            ));
        }
        let tree_seq_len = tree_tokens.len();
        let mask_stride = prefix_len.checked_add(tree_seq_len).ok_or_else(|| {
            anyhow!("forward_tree_verify_gpu: prefix_len + tree_seq_len overflow")
        })?;
        ensure!(
            tree_mask.len() == tree_seq_len * mask_stride,
            "forward_tree_verify_gpu: tree_mask len {} != tree_seq_len({}) * mask_stride({})",
            tree_mask.len(),
            tree_seq_len,
            mask_stride
        );
        ensure!(
            tree_positions_flat.len() == tree_seq_len * 4,
            "forward_tree_verify_gpu: tree_positions len {} != tree_seq_len({}) * 4",
            tree_positions_flat.len(),
            tree_seq_len
        );
        ensure!(
            hidden_collector.seq_len() == tree_seq_len,
            "forward_tree_verify_gpu: collector seq_len {} != tree_seq_len {}",
            hidden_collector.seq_len(),
            tree_seq_len
        );
        ensure!(
            hidden_collector.hidden_size() == self.cfg.hidden_size as usize,
            "forward_tree_verify_gpu: collector hidden_size {} != model hidden_size {}",
            hidden_collector.hidden_size(),
            self.cfg.hidden_size
        );
        ensure!(
            prefix_len + tree_seq_len <= kv_cache.max_seq_len as usize,
            "forward_tree_verify_gpu: prefix_len {} + tree_seq_len {} > kv_cache.max_seq_len {}",
            prefix_len,
            tree_seq_len,
            kv_cache.max_seq_len
        );
        self.ensure_gpu_cache_primed()?;
        hidden_collector.reset();
        GPU_CACHE.with(|cell| -> Result<Vec<f32>> {
            let mut guard = cell.borrow_mut();
            let cache = guard
                .as_mut()
                .ok_or_else(|| anyhow!("forward_tree_verify_gpu: GPU_CACHE not initialized"))?;
            ensure!(
                gpu_cache_matches_model(cache, self),
                "forward_tree_verify_gpu: GPU_CACHE belongs to a different Qwen35Model"
            );
            let device = &cache.device;
            kv_cache.bind_fa_producer(device)?;
            kv_cache.ensure_fa_backing(mask_stride)?;
            let registry = &mut cache.registry;
            let cfg = &self.cfg;
            let mut hidden = embed_tokens_gpu(
                tree_tokens,
                &self.token_embd,
                self.token_embd_native.as_ref(),
                cfg.vocab_size,
                cfg.hidden_size,
                device,
                registry,
            )
            .context("forward_tree_verify_gpu: embed tree tokens")?;
            let tree_mask_buf =
                upload_tree_f32_pooled(device, tree_mask, vec![tree_seq_len, mask_stride])
                    .context("forward_tree_verify_gpu: upload tree_mask")?;
            let tree_pos_buf =
                upload_tree_i32_pooled(device, tree_positions_flat, vec![tree_seq_len, 4])
                    .context("forward_tree_verify_gpu: upload tree_positions")?;
            let attn_shape_base = super::gpu_full_attn::Qwen35TreeVerifyLayerShape {
                hidden_size: cfg.hidden_size,
                num_q_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                tree_seq_len: tree_seq_len as u32,
                cache_prefix_len: prefix_len as u32,
                kv_capacity: kv_cache.full_attn_capacity(),
                mask_stride: mask_stride as u32,
                rotary_dim: cfg.rotary_dim,
                freq_base: cfg.rope_theta as f32,
                mrope_section: cfg.mrope_section,
                rms_norm_eps: cfg.rms_norm_eps,
                attn_output_gate: cfg.attn_output_gate,
            };
            for (layer_idx, layer_gpu) in cache.layer_weights.iter().enumerate() {
                let attn = match layer_gpu {
                    LayerWeightsGpu::FullAttn { attn, .. } => attn,
                    LayerWeightsGpu::LinearAttn { .. } => {
                        return Err(anyhow!(
                            "forward_tree_verify_gpu: layer {layer_idx} is LinearAttn; \
                             tree-verify supports full-attention layers only"
                        ));
                    }
                };
                let full_attn_rank = match kv_cache.slot_index_for_layer(layer_idx as u32) {
                    Some(super::kv_cache::LayerSlot::Full(rank)) => rank as usize,
                    other => {
                        return Err(anyhow!(
                            "forward_tree_verify_gpu: layer {layer_idx}: expected FullAttn slot, got {:?}",
                            other
                        ))
                    }
                };
                let slot = &mut kv_cache.full_attn[full_attn_rank];
                let k_cache = slot.k.as_mut().ok_or_else(|| {
                    anyhow!("forward_tree_verify_gpu: F32 K cache missing for layer {layer_idx}")
                })?;
                let v_cache = slot.v.as_mut().ok_or_else(|| {
                    anyhow!("forward_tree_verify_gpu: F32 V cache missing for layer {layer_idx}")
                })?;
                let enc = device
                    .command_encoder().map(crate::inference::native_observation::encoder)
                    .context("forward_tree_verify_gpu: command_encoder")?;
                let ffn = match layer_gpu {
                    LayerWeightsGpu::FullAttn { ffn, .. } => ffn,
                    LayerWeightsGpu::LinearAttn { .. } => unreachable!(),
                };
                hidden = match ffn {
                    FfnWeightsGpu::DenseQ(ffn_q) => {
                        let shape = super::gpu_full_attn::Qwen35TreeVerifyFullLayerShapeQ {
                            attn: attn_shape_base,
                            intermediate_size: ffn_q.intermediate_size,
                        };
                        super::gpu_full_attn::qwen35_tree_verify_full_layer_q(
                            enc,
                            device,
                            registry,
                            &hidden,
                            &tree_mask_buf,
                            &tree_pos_buf,
                            k_cache,
                            v_cache,
                            attn,
                            ffn_q,
                            shape,
                        )
                        .with_context(|| format!("forward_tree_verify_gpu: dense layer {layer_idx}"))?
                    }
                    FfnWeightsGpu::MoeQ(moe_q) => {
                        let moe_cfg = cfg.moe.as_ref().ok_or_else(|| {
                            anyhow!(
                                "forward_tree_verify_gpu: layer {layer_idx} is MoeQ \
                                 but model has no moe config"
                            )
                        })?;
                        let shape = super::gpu_full_attn::Qwen35TreeVerifyFullLayerShapeQMoe {
                            attn: attn_shape_base,
                            moe: MoeFfnShape {
                                hidden_size: cfg.hidden_size,
                                num_experts: moe_cfg.num_experts,
                                num_experts_per_tok: moe_cfg.num_experts_per_tok,
                                moe_intermediate_size: moe_cfg.moe_intermediate_size,
                                shared_intermediate_size: moe_cfg.shared_expert_intermediate_size,
                            },
                        };
                        super::gpu_full_attn::qwen35_tree_verify_full_layer_q_moe(
                            enc,
                            device,
                            registry,
                            &hidden,
                            &tree_mask_buf,
                            &tree_pos_buf,
                            k_cache,
                            v_cache,
                            attn,
                            moe_q,
                            shape,
                        )
                        .with_context(|| format!("forward_tree_verify_gpu: moe layer {layer_idx}"))?
                    }
                    _ => {
                        return Err(anyhow!(
                            "forward_tree_verify_gpu: layer {layer_idx} has unsupported FFN variant \
                             (expected DenseQ or MoeQ; F16/F32 variants not supported in tree-verify)"
                        ));
                    }
                };
                // Tree rows are completed by the layer helper, but their cursor
                // is owned independently by EAGLE. Preserve only the written
                // high water so a later backing replacement retains this prefix.
                slot.initialized_len[0] = slot.initialized_len[0].max(mask_stride as u32);
                if let Some(capture_idx) = hidden_collector.capture_index_for(layer_idx) {
                    let slab = download_f32(&hidden).with_context(|| {
                        format!("forward_tree_verify_gpu: download capture layer {layer_idx}")
                    })?;
                    hidden_collector
                        .write_layer_slab(capture_idx, &slab)
                        .with_context(|| {
                            format!("forward_tree_verify_gpu: write capture layer {layer_idx}")
                        })?;
                }
            }
            ensure!(
                hidden_collector.is_complete(),
                "forward_tree_verify_gpu: hidden collector incomplete after {} layers",
                cache.layer_weights.len()
            );
            apply_output_head_gpu(
                device,
                registry,
                &hidden,
                &cache.output_head,
                tree_seq_len as u32,
                cfg.hidden_size,
                cfg.vocab_size,
                cfg.rms_norm_eps,
            )
            .context("forward_tree_verify_gpu: output head")
        })
    }
}

fn upload_tree_f32_pooled(
    device: &MlxDevice,
    data: &[f32],
    shape: Vec<usize>,
) -> Result<MlxBuffer> {
    let bytes = data
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("upload_tree_f32_pooled: byte size overflow"))?;
    let mut buf = super::decode_pool::pooled_alloc_buffer(device, bytes, DType::F32, shape)
        .map_err(|e| anyhow!("upload_tree_f32_pooled: alloc: {e}"))?;
    buf.as_mut_slice::<f32>()
        .map_err(|e| anyhow!("upload_tree_f32_pooled: slice: {e}"))?
        .copy_from_slice(data);
    Ok(buf)
}

fn upload_tree_i32_pooled(
    device: &MlxDevice,
    data: &[i32],
    shape: Vec<usize>,
) -> Result<MlxBuffer> {
    let bytes = data
        .len()
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| anyhow!("upload_tree_i32_pooled: byte size overflow"))?;
    let mut buf = super::decode_pool::pooled_alloc_buffer(device, bytes, DType::I32, shape)
        .map_err(|e| anyhow!("upload_tree_i32_pooled: alloc: {e}"))?;
    buf.as_mut_slice::<i32>()
        .map_err(|e| anyhow!("upload_tree_i32_pooled: slice: {e}"))?
        .copy_from_slice(data);
    Ok(buf)
}
