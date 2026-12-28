//! ADR-037 Phase E4b — EAGLE-3 drafter forward primitives.
//!
//! Mirrors `src/inference/spec_decode/dflash/forward.rs` pattern but
//! adapted for the EAGLE-3 1-layer drafter. Each function dispatches
//! one stage of the forward pass; the orchestrator (Phase E4b.6,
//! future iter) chains them.
//!
//! ## Current sub-phase coverage
//!
//! - **E4b.1** `tensors.rs`: GPU upload pipeline (SHIPPED).
//! - **E4b.2** `dispatch_eagle3_fc` (this file): projects
//!   `[seq, num_aux * H]` → `[seq, H]` via the BF16 `fc.weight`.
//! - **E4b.3** norms + concat (input_layernorm, hidden_norm,
//!   concat_2x_hidden) per vLLM `llama_eagle3.py:102-106`.
//! - **E4b.4** Q/K/V projections from the [seq, 2*hidden] concat
//!   input (optional attention_bias).
//! - **E4b.5a/b** Optional Qwen-style Q/K head-norm + tree-position-
//!   aware RoPE.
//! - **E4b.6** tree_attention dispatch via Phase E1 kernel (+ dk128
//!   retrofit for Qwen 3.6 27B).
//! - **E4b.7** O projection + residual add.
//! - **E4b.8** SwiGLU MLP (down(silu(gate) * up)).
//! - **E4b.9** final norm + lm_head with tied/untied lm_head handling.
//! - **E4b.10b.1** Q/K/V permute (seq-outer ↔ head-outer).
//! - **E4b.10b.2** post_attention_layernorm + full forward
//!   orchestrator (`dispatch_eagle3_drafter_forward` — public API).

use super::config::Eagle3DrafterConfig;
use super::kv_cache::DrafterKvCache;
use super::tensors::Eagle3DrafterTensors;
use crate::inference::models::qwen35::gpu_full_attn::{apply_imrope, apply_linear_projection_f32};
use anyhow::{anyhow, Context, Result};
use mlx_native::ops::add_bias_row_2d::{
    dispatch_add_bias_row_2d_f32, register as register_add_bias_row_2d,
};
use mlx_native::ops::elementwise::elementwise_add;
use mlx_native::ops::feature_concat::{
    dispatch_feature_concat_f32, register as register_feature_concat,
};
use mlx_native::ops::rms_norm::dispatch_rms_norm;
use mlx_native::ops::silu_mul::dispatch_silu_mul;
use mlx_native::ops::transpose::permute_021_f32;
use mlx_native::ops::tree_attention::{self as tree_attn_ops, TreeAttentionParams};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};

/// Register the mlx-native kernels used only by the EAGLE3 forward path.
///
/// `KernelRegistry::new()` intentionally does not include these optional
/// shader families. Call this once when constructing a long-lived inference
/// registry; calling it from the per-token path would invalidate cached
/// pipelines because `register_source` replaces existing entries.
pub fn register_eagle3_forward_kernels(registry: &mut KernelRegistry) {
    register_feature_concat(registry);
    register_add_bias_row_2d(registry);
}

/// EAGLE-3 FC projection.
///
/// Mirrors vLLM `Eagle3LlamaForCausalLM::combine_hidden_states` last
/// step (`llama_eagle3.py:407` `return self.model.fc(hidden_states)`).
/// Projects the concatenated multi-aux hidden tensor
/// `[seq, num_aux * target_hidden_size]` (which `Eagle3HiddenCollector`
/// produces) down to the drafter's hidden_size:
///
/// ```text
///   output[s, h] = sum over k of input[s, k] * fc_weight[h, k]
/// ```
///
/// Where `fc_weight: [hidden_size, fc_input_size]` BF16 and
/// `fc_input_size = num_aux * target_hidden_size`.
///
/// # Arguments
/// * `concat_hidden_gpu` — F32 buffer of shape
///   `[seq_len, fc_input_size]`. Caller uploads `Eagle3HiddenCollector::
///   concatenated_hidden()` to GPU before this call.
/// * `tensors` — uploaded drafter weights from Phase E4b.1.
/// * `cfg` — drafter config (provides expected dims for validation).
/// * `seq_len` — number of token positions in `concat_hidden_gpu`.
///
/// Returns the output buffer `[seq_len, hidden_size]` F32. Caller
/// commits the encoder.
pub fn dispatch_eagle3_fc(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    concat_hidden_gpu: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // Codex /cfa E4b.2 Critical (2026-05-22): input dtype must be
    // F32. apply_linear_projection_f32 only debug-asserts this;
    // a release build with BF16/U8 input would mis-stride reads.
    // Fail-fast here at the wrapper.
    if concat_hidden_gpu.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_fc: concat_hidden dtype must be F32, got {:?}",
            concat_hidden_gpu.dtype()
        ));
    }
    // Codex /cfa E4b.2 Major (2026-05-22): use try_from instead of
    // `as u32` to catch silent truncation on adversarial config.
    let fc_in_usize = cfg.fc_input_size();
    let hidden_usize = cfg.hidden_size;
    let fc_in: u32 = u32::try_from(fc_in_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_fc: fc_input_size ({}) exceeds u32::MAX",
            fc_in_usize
        )
    })?;
    let hidden: u32 = u32::try_from(hidden_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_fc: hidden_size ({}) exceeds u32::MAX",
            hidden_usize
        )
    })?;
    // Codex /cfa E4b.2 Major (2026-05-22): checked multiply for the
    // expected element count. Otherwise large seq_len could wrap on
    // release and let an undersized buffer pass validation.
    let expected_input_elems = (seq_len as usize).checked_mul(fc_in_usize).ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_fc: seq_len ({}) * fc_input_size ({}) overflows usize",
            seq_len,
            fc_in_usize
        )
    })?;
    let actual_elems = concat_hidden_gpu.element_count();
    if actual_elems != expected_input_elems {
        return Err(anyhow!(
            "dispatch_eagle3_fc: concat_hidden has {} elements, expected {} (seq_len={} * fc_input_size={})",
            actual_elems, expected_input_elems, seq_len, fc_in
        ));
    }
    apply_linear_projection_f32(
        encoder,
        registry,
        device,
        concat_hidden_gpu,
        &tensors.fc,
        seq_len,
        fc_in,
        hidden,
    )
    .context("dispatch_eagle3_fc")
}

// ----------------------------------------------------------------
// Phase E4b.3 — first-layer pre-attention norms + concat
// ----------------------------------------------------------------
//
// Per vLLM `llama_eagle3.py:102-106`:
//
//     embeds = self.input_layernorm(embeds)
//     hidden_states, residual = self._residual_norm(hidden_states)
//     hidden_states = torch.cat([embeds, hidden_states], dim=-1)
//
// `_residual_norm` is `hidden_norm` per `llama_eagle3.py:69-75`.
// The concat is along the last dim (feature axis) yielding the
// `[seq, 2 * hidden_size]` input to Q/K/V projections.

/// Maximum `dim` that survives `as f32` without precision loss.
/// Above 2^24, f32 mantissa rounds to even — params[1] would lose
/// integer fidelity. Codex /cfa E4b.3 Minor (2026-05-22).
const RMS_NORM_DIM_F32_EXACT_MAX: u32 = 1 << 24;

/// Build the `[eps, dim]` F32 params buffer required by
/// `dispatch_rms_norm`. Allocates a fresh tiny buffer per call.
fn alloc_rms_norm_params_eagle3(device: &MlxDevice, eps: f32, dim: u32) -> Result<MlxBuffer> {
    if dim > RMS_NORM_DIM_F32_EXACT_MAX {
        return Err(anyhow!(
            "alloc_rms_norm_params_eagle3: dim {} exceeds 2^24 — `as f32` would round-to-even",
            dim
        ));
    }
    let mut params = device
        .alloc_buffer(8, DType::F32, vec![2])
        .map_err(|e| anyhow!("alloc eagle3 rms_norm params: {e}"))?;
    let slice = params
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("eagle3 rms_norm params slice: {e}"))?;
    slice[0] = eps;
    slice[1] = dim as f32;
    Ok(params)
}

/// Shared internal helper: RMSNorm an `[seq, hidden_size]` F32
/// tensor against the given F32 RMSNorm weight. Returns a freshly
/// allocated F32 output buffer. Used by both `input_layernorm` and
/// `hidden_norm` since they have the same shape contract and
/// dtype rules.
///
/// Codex /cfa E4b.3 (preemptive applies E4b.2 patterns):
/// - dtype check at boundary (input + weight must be F32)
/// - u32::try_from for hidden_size
/// - checked_mul for element count
fn dispatch_eagle3_rms_norm_seq_x_hidden(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    norm_weight: &MlxBuffer,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
    label: &str,
) -> Result<MlxBuffer> {
    if input.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_rms_norm ({}): input dtype must be F32, got {:?}",
            label,
            input.dtype()
        ));
    }
    if norm_weight.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_rms_norm ({}): norm weight dtype must be F32 (RMSNorm \
             weights cast BF16→F32 at upload per ADR-030 iter-106), got {:?}",
            label,
            norm_weight.dtype()
        ));
    }
    // Codex /cfa E4b.3 Major (2026-05-22): reject zero seq_len. A
    // zero-element dispatch is structurally meaningless and existing
    // kernels (e.g. mlx-native::ops::rms_norm) reject zero rows.
    if seq_len == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_rms_norm ({}): seq_len must be > 0",
            label
        ));
    }
    let hidden_usize = cfg.hidden_size;
    if hidden_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_rms_norm ({}): hidden_size must be > 0",
            label
        ));
    }
    let hidden: u32 = u32::try_from(hidden_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_rms_norm ({}): hidden_size ({}) exceeds u32::MAX",
            label,
            hidden_usize
        )
    })?;
    // Codex /cfa E4b.3 Critical 3 (2026-05-22): validate weight
    // element count. Wrappers receive `&tensors.input_layernorm`
    // which is upload-time-validated, but the internal helper's
    // contract is "F32 RMSNorm weight" — adding the length check
    // here surfaces shape mismatches before the kernel reads past
    // the gain buffer.
    if norm_weight.element_count() != hidden_usize {
        return Err(anyhow!(
            "dispatch_eagle3_rms_norm ({}): weight has {} elements, expected hidden_size {}",
            label,
            norm_weight.element_count(),
            hidden_usize
        ));
    }
    let expected_elems = (seq_len as usize)
        .checked_mul(hidden_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_rms_norm ({}): seq_len ({}) * hidden_size ({}) overflows usize",
                label,
                seq_len,
                hidden_usize
            )
        })?;
    let actual = input.element_count();
    if actual != expected_elems {
        return Err(anyhow!(
            "dispatch_eagle3_rms_norm ({}): input has {} elements, expected {} (seq_len={} * hidden_size={})",
            label, actual, expected_elems, seq_len, hidden
        ));
    }
    // Codex /cfa E4b.3 Critical 1 (2026-05-22): checked byte multiply.
    // Without this, `expected_elems * 4` could overflow usize on
    // release, causing alloc_buffer to allocate too small.
    let out_bytes = expected_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_rms_norm ({}): expected_elems ({}) * 4 overflows usize",
                label,
                expected_elems
            )
        })?;
    let out = device
        .alloc_buffer(out_bytes, DType::F32, vec![seq_len as usize, hidden_usize])
        .map_err(|e| anyhow!("alloc {label} output: {e}"))?;
    let params = alloc_rms_norm_params_eagle3(device, cfg.rms_norm_eps, hidden)?;
    dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        input,
        norm_weight,
        &out,
        &params,
        seq_len,
        hidden,
    )
    .with_context(|| format!("dispatch_rms_norm {label}"))?;
    Ok(out)
}

/// Dispatch `input_layernorm` of the embedded input tokens.
///
/// Mirrors vLLM `llama_eagle3.py:104` `embeds =
/// self.input_layernorm(embeds)`. Input: `[seq, hidden_size]` F32
/// embedding lookup result. Output: `[seq, hidden_size]` F32
/// normalized embeds, ready for concat with the hidden-states branch.
pub fn dispatch_eagle3_input_layernorm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    embeds_gpu: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    dispatch_eagle3_rms_norm_seq_x_hidden(
        encoder,
        registry,
        device,
        embeds_gpu,
        &tensors.input_layernorm,
        cfg,
        seq_len,
        "input_layernorm",
    )
}

/// Dispatch `hidden_norm` of the FC-projected target hidden state.
///
/// Mirrors vLLM `llama_eagle3.py:69` (`self.hidden_norm =
/// RMSNorm(config.hidden_size, ...)`) + line 84-86 / 91-93
/// (`_residual_norm` applies `hidden_norm`). Input: `[seq, hidden_size]`
/// F32 — typically the output of `dispatch_eagle3_fc`. Output:
/// `[seq, hidden_size]` F32 normalized, ready for concat.
pub fn dispatch_eagle3_hidden_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    fc_output_gpu: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // The production encoder uses MTLDispatchTypeConcurrent. The FC
    // projection that normally produces `fc_output_gpu` may therefore still
    // be running when this RMSNorm is encoded unless the RAW edge is made
    // explicit. CPU-uploaded unit inputs hid this dependency historically.
    encoder.memory_barrier();
    dispatch_eagle3_rms_norm_seq_x_hidden(
        encoder,
        registry,
        device,
        fc_output_gpu,
        &tensors.hidden_norm,
        cfg,
        seq_len,
        "hidden_norm",
    )
}

/// Concatenate `[seq, hidden_size]` embeds (column-left) with
/// `[seq, hidden_size]` hidden-states (column-right) into a fresh
/// `[seq, 2 * hidden_size]` F32 buffer.
///
/// Per vLLM `llama_eagle3.py:106`: `hidden_states = torch.cat(
/// [embeds, hidden_states], dim=-1)`. The output is the input to
/// the layer-0 Q/K/V projections (which have input width
/// `2 * hidden_size` — see `Eagle3DrafterConfig::qkv_input_width`).
///
/// Uses mlx-native's `dispatch_feature_concat_f32` primitive (a
/// strided memcpy — no FP arithmetic, byte-identical to the
/// reference torch.cat for any F32 input).
pub fn dispatch_eagle3_concat_2x_hidden(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    embeds_normed: &MlxBuffer,
    hidden_normed: &MlxBuffer,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    if embeds_normed.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_concat_2x_hidden: embeds_normed dtype must be F32, got {:?}",
            embeds_normed.dtype()
        ));
    }
    if hidden_normed.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_concat_2x_hidden: hidden_normed dtype must be F32, got {:?}",
            hidden_normed.dtype()
        ));
    }
    // Codex /cfa E4b.3 Major (2026-05-22): reject zero seq_len.
    if seq_len == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_concat_2x_hidden: seq_len must be > 0"
        ));
    }
    let hidden_usize = cfg.hidden_size;
    if hidden_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_concat_2x_hidden: hidden_size must be > 0"
        ));
    }
    let hidden: u32 = u32::try_from(hidden_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_concat_2x_hidden: hidden_size ({}) exceeds u32::MAX",
            hidden_usize
        )
    })?;
    let dst_stride: u32 = hidden.checked_mul(2).ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_concat_2x_hidden: 2 * hidden_size ({}) exceeds u32::MAX",
            hidden_usize
        )
    })?;
    let per_branch_elems = (seq_len as usize)
        .checked_mul(hidden_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_concat_2x_hidden: seq_len ({}) * hidden_size ({}) overflows usize",
                seq_len,
                hidden_usize
            )
        })?;
    let total_elems = per_branch_elems.checked_mul(2).ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_concat_2x_hidden: dst total elements (2 * {}) overflows usize",
            per_branch_elems
        )
    })?;
    if embeds_normed.element_count() != per_branch_elems {
        return Err(anyhow!(
            "dispatch_eagle3_concat_2x_hidden: embeds_normed has {} elements, expected {} (seq_len={} * hidden_size={})",
            embeds_normed.element_count(),
            per_branch_elems,
            seq_len,
            hidden
        ));
    }
    if hidden_normed.element_count() != per_branch_elems {
        return Err(anyhow!(
            "dispatch_eagle3_concat_2x_hidden: hidden_normed has {} elements, expected {} (seq_len={} * hidden_size={})",
            hidden_normed.element_count(),
            per_branch_elems,
            seq_len,
            hidden
        ));
    }
    // Codex /cfa E4b.3 Critical 2 (2026-05-22): checked byte multiply
    // for dst allocation.
    let total_bytes = total_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_concat_2x_hidden: total_elems ({}) * 4 overflows usize",
                total_elems
            )
        })?;
    let dst = device
        .alloc_buffer(
            total_bytes,
            DType::F32,
            vec![seq_len as usize, 2 * hidden_usize],
        )
        .map_err(|e| anyhow!("alloc concat output: {e}"))?;
    // Both normalized branches are GPU-produced in the full drafter chain.
    // Order their writes before the concurrent concat readers.
    encoder.memory_barrier();
    // Marker — concat dispatch is appended below.
    // Copy embeds → dst columns [0, hidden).
    dispatch_feature_concat_f32(
        encoder,
        registry,
        device.metal_device(),
        embeds_normed,
        &dst,
        seq_len,
        hidden,
        0,
        dst_stride,
    )
    .context("dispatch_feature_concat_f32 embeds branch")?;
    // Copy hidden → dst columns [hidden, 2*hidden).
    dispatch_feature_concat_f32(
        encoder,
        registry,
        device.metal_device(),
        hidden_normed,
        &dst,
        seq_len,
        hidden,
        hidden,
        dst_stride,
    )
    .context("dispatch_feature_concat_f32 hidden branch")?;
    // The two concat dispatches write disjoint columns and may overlap, but
    // every Q/K/V projection that follows reads the complete destination.
    // One barrier here preserves that useful Q/K/V overlap without forcing a
    // redundant barrier before each projection.
    encoder.memory_barrier();
    Ok(dst)
}

// ----------------------------------------------------------------
// Phase E4b.4 — Q/K/V projections from the concat input
// ----------------------------------------------------------------
//
// Per vLLM `llama_eagle3.py:111-115`: after the concat step produces
// `[seq, 2 * hidden_size]`, the layer-0 Q/K/V projections map it to:
//   - Q: `[seq, num_q_heads * head_dim]`
//   - K: `[seq, num_kv_heads * head_dim]`
//   - V: `[seq, num_kv_heads * head_dim]`
//
// Each projection is a BF16 GEMM (or GEMV for seq=1) wrapping
// `apply_linear_projection_f32`. Optional per-projection bias-add
// (configurable via `attention_bias`) is applied as a fused
// post-step via `dispatch_add_bias_row_2d_f32`.

/// Internal helper: dispatch one projection (`weight @ input^T`) +
/// optional bias-add. Returns the F32 output buffer.
///
/// Codex /cfa patterns applied:
/// - input dtype check at boundary (must be F32)
/// - u32::try_from for usize→u32 conversions
/// - checked_mul for both element-count + byte-multiply
/// - bias.element_count() validated against `out_features`
/// - zero-seq rejection
#[allow(clippy::too_many_arguments)]
fn dispatch_eagle3_projection_with_optional_bias(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    bias: Option<&MlxBuffer>,
    seq_len: u32,
    in_features_usize: usize,
    out_features_usize: usize,
    label: &str,
) -> Result<MlxBuffer> {
    if input.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): input dtype must be F32, got {:?}",
            label,
            input.dtype()
        ));
    }
    if seq_len == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): seq_len must be > 0",
            label
        ));
    }
    if in_features_usize == 0 || out_features_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): in_features ({}) and out_features ({}) must be > 0",
            label,
            in_features_usize,
            out_features_usize
        ));
    }
    let in_features: u32 = u32::try_from(in_features_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_projection ({}): in_features ({}) exceeds u32::MAX",
            label,
            in_features_usize
        )
    })?;
    let out_features: u32 = u32::try_from(out_features_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_projection ({}): out_features ({}) exceeds u32::MAX",
            label,
            out_features_usize
        )
    })?;
    // Validate input element count.
    let expected_in_elems = (seq_len as usize)
        .checked_mul(in_features_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_projection ({}): seq_len ({}) * in_features ({}) overflows usize",
                label,
                seq_len,
                in_features_usize
            )
        })?;
    if input.element_count() != expected_in_elems {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): input has {} elements, expected {} (seq_len={} * in_features={})",
            label,
            input.element_count(),
            expected_in_elems,
            seq_len,
            in_features
        ));
    }
    // Validate weight dtype + element count.
    if weight.dtype() != DType::BF16 {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): weight dtype must be BF16, got {:?}",
            label,
            weight.dtype()
        ));
    }
    let expected_w_elems = out_features_usize
        .checked_mul(in_features_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_projection ({}): out * in overflows usize",
                label
            )
        })?;
    if weight.element_count() != expected_w_elems {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): weight has {} elements, expected {} (out * in = {} * {})",
            label,
            weight.element_count(),
            expected_w_elems,
            out_features,
            in_features
        ));
    }
    // Validate bias if present.
    if let Some(b) = bias {
        if b.dtype() != DType::F32 {
            return Err(anyhow!(
                "dispatch_eagle3_projection ({}): bias dtype must be F32 (cast from BF16 at upload), got {:?}",
                label,
                b.dtype()
            ));
        }
        if b.element_count() != out_features_usize {
            return Err(anyhow!(
                "dispatch_eagle3_projection ({}): bias has {} elements, expected out_features {}",
                label,
                b.element_count(),
                out_features
            ));
        }
    }
    // Codex /cfa E4b.4 Major (2026-05-22): bound the OUTPUT product
    // before the callee allocates `(seq_len * out_features) * 4` bytes
    // (where the multiply is `u32` and can wrap). Also relevant for
    // the bias-add kernel which computes `params.m * params.n` as
    // uint internally — products above u32::MAX corrupt the grid.
    let out_elems_usize = (seq_len as usize)
        .checked_mul(out_features_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_projection ({}): seq_len ({}) * out_features ({}) overflows usize",
                label,
                seq_len,
                out_features_usize
            )
        })?;
    if out_elems_usize > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_projection ({}): output elements ({}) exceeds u32::MAX (downstream kernels use u32 grid)",
            label,
            out_elems_usize
        ));
    }
    // Dispatch the matmul.
    let out = apply_linear_projection_f32(
        encoder,
        registry,
        device,
        input,
        weight,
        seq_len,
        in_features,
        out_features,
    )
    .with_context(|| format!("apply_linear_projection_f32 {label}"))?;
    // Optional bias add — `add_bias_row_2d_f32` broadcasts `[N]` bias
    // across rows of the `[M, N]` output, in-place.
    if let Some(b) = bias {
        // Memory barrier between the matmul (writes `out`) and the
        // bias-add (reads+writes `out` in-place). Metal command
        // encoders don't insert implicit barriers between sequential
        // compute dispatches with R/W dependency on the same buffer
        // (mirrors qwen35/gpu_full_attn.rs:901 pattern).
        encoder.memory_barrier();
        dispatch_add_bias_row_2d_f32(
            encoder,
            registry,
            device.metal_device(),
            &out,
            b,
            &out,
            seq_len,
            out_features,
        )
        .with_context(|| format!("dispatch_add_bias_row_2d_f32 {label}"))?;
    }
    Ok(out)
}

/// Dispatch the Q projection from the layer-0 concat input.
///
/// Input: `[seq, 2 * hidden_size]` F32 (output of
/// `dispatch_eagle3_concat_2x_hidden`).
/// Weight: `[num_q_heads * head_dim, 2 * hidden_size]` BF16.
/// Optional bias: `[num_q_heads * head_dim]` F32.
/// Output: `[seq, num_q_heads * head_dim]` F32.
pub fn dispatch_eagle3_q_proj(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    concat_input: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        concat_input,
        &tensors.q_proj,
        tensors.q_bias.as_ref(),
        seq_len,
        cfg.qkv_input_width(),
        cfg.q_proj_out(),
        "q_proj",
    )
}

/// Dispatch the K projection from the layer-0 concat input.
///
/// Input: `[seq, 2 * hidden_size]` F32. Weight: BF16. Optional bias.
/// Output: `[seq, num_kv_heads * head_dim]` F32.
pub fn dispatch_eagle3_k_proj(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    concat_input: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        concat_input,
        &tensors.k_proj,
        tensors.k_bias.as_ref(),
        seq_len,
        cfg.qkv_input_width(),
        cfg.kv_proj_out(),
        "k_proj",
    )
}

/// Dispatch the V projection from the layer-0 concat input.
///
/// Input: `[seq, 2 * hidden_size]` F32. Weight: BF16. Optional bias.
/// Output: `[seq, num_kv_heads * head_dim]` F32.
pub fn dispatch_eagle3_v_proj(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    concat_input: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        concat_input,
        &tensors.v_proj,
        tensors.v_bias.as_ref(),
        seq_len,
        cfg.qkv_input_width(),
        cfg.kv_proj_out(),
        "v_proj",
    )
}

// ----------------------------------------------------------------
// Phase E4b.5a — Q/K per-head RMSNorm (Qwen-style)
// ----------------------------------------------------------------
//
// Per-head normalization: input `[seq, num_heads, head_dim]` flat
// gets RMSNorm applied along the `head_dim` axis using the F32
// `q_norm.weight` / `k_norm.weight` of shape `[head_dim]`.
//
// The flat input layout `[seq * num_heads * head_dim]` lets us
// dispatch `dispatch_rms_norm` with rows = seq * num_heads,
// dim = head_dim (same trick as
// `dflash::forward::dispatch_dflash_head_norm`).
//
// Gated by `cfg.use_qk_norm` (Qwen-3 style). Llama-style targets
// have this off and the dispatch is skipped at the orchestrator.

/// Internal helper for both Q and K head-norms. Returns a freshly
/// allocated F32 output of the same shape as `proj`.
#[allow(clippy::too_many_arguments)]
fn dispatch_eagle3_head_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    proj: &MlxBuffer,
    norm_weight: &MlxBuffer,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
    num_heads: u32,
    label: &str,
) -> Result<MlxBuffer> {
    if proj.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): proj dtype must be F32, got {:?}",
            label,
            proj.dtype()
        ));
    }
    if norm_weight.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): norm weight dtype must be F32 (BF16→F32 at upload), got {:?}",
            label,
            norm_weight.dtype()
        ));
    }
    if seq_len == 0 || num_heads == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): seq_len ({}) and num_heads ({}) must both be > 0",
            label,
            seq_len,
            num_heads
        ));
    }
    let head_dim_usize = cfg.head_dim;
    if head_dim_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): head_dim must be > 0",
            label
        ));
    }
    let head_dim: u32 = u32::try_from(head_dim_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_head_norm ({}): head_dim ({}) exceeds u32::MAX",
            label,
            head_dim_usize
        )
    })?;
    if head_dim > RMS_NORM_DIM_F32_EXACT_MAX {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): head_dim ({}) exceeds 2^24 — params[1] would lose F32 precision",
            label,
            head_dim
        ));
    }
    if norm_weight.element_count() != head_dim_usize {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): weight has {} elements, expected head_dim {}",
            label,
            norm_weight.element_count(),
            head_dim
        ));
    }
    // rows = seq * num_heads. checked + bounded by u32::MAX for the
    // kernel's grid (mirrors E4b.4 output-product bound).
    let rows_usize = (seq_len as usize)
        .checked_mul(num_heads as usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_head_norm ({}): seq_len ({}) * num_heads ({}) overflows usize",
                label,
                seq_len,
                num_heads
            )
        })?;
    if rows_usize > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): rows ({}) exceeds u32::MAX",
            label,
            rows_usize
        ));
    }
    let rows: u32 = rows_usize as u32;
    // expected element count for proj = rows * head_dim
    let expected_elems = rows_usize.checked_mul(head_dim_usize).ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_head_norm ({}): rows ({}) * head_dim ({}) overflows usize",
            label,
            rows_usize,
            head_dim_usize
        )
    })?;
    if proj.element_count() != expected_elems {
        return Err(anyhow!(
            "dispatch_eagle3_head_norm ({}): proj has {} elements, expected {} (rows={} * head_dim={})",
            label, proj.element_count(), expected_elems, rows, head_dim
        ));
    }
    let out_bytes = expected_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_head_norm ({}): expected_elems ({}) * 4 overflows usize",
                label,
                expected_elems
            )
        })?;
    let out = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![seq_len as usize, num_heads as usize, head_dim_usize],
        )
        .map_err(|e| anyhow!("alloc {label} output: {e}"))?;
    let params = alloc_rms_norm_params_eagle3(device, cfg.rms_norm_eps, head_dim)?;
    // Codex /cfa E4b.5a Major (2026-05-22): RAW barrier before
    // dispatch_rms_norm reads `proj`. Q/K head-norm is chained
    // after q_proj/k_proj in the orchestrator (E4b.6+), and Metal
    // serial command queues don't insert implicit barriers between
    // sequential compute dispatches with R/W dependency on the
    // same buffer (see E4b.4 commit message — same class of bug
    // caused diffs 0.156-0.794 there). Insert at the wrapper so
    // callers don't have to remember.
    encoder.memory_barrier();
    dispatch_rms_norm(
        encoder,
        registry,
        device.metal_device(),
        proj,
        norm_weight,
        &out,
        &params,
        rows,
        head_dim,
    )
    .with_context(|| format!("dispatch_rms_norm {label}"))?;
    Ok(out)
}

/// Per-head RMSNorm on the Q projection output.
///
/// Input: `[seq, num_q_heads * head_dim]` F32 (q_proj output).
/// Output: `[seq, num_q_heads, head_dim]` F32 normalized.
/// Returns an error if `cfg.use_qk_norm = false` (the orchestrator
/// must check the gate; calling this in non-QK-norm mode is a bug).
pub fn dispatch_eagle3_q_head_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q_proj_out: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // Codex /cfa E4b.5a Major (2026-05-22): enforce config gate at
    // the wrapper. Without this, an inconsistent (cfg=false, tensor=Some)
    // bundle would silently apply Q-norm in non-QK mode, feeding wrong
    // values into RoPE.
    if !cfg.use_qk_norm {
        return Err(anyhow!(
            "dispatch_eagle3_q_head_norm: cfg.use_qk_norm is false — orchestrator must check the gate before calling"
        ));
    }
    let q_norm = tensors.q_norm.as_ref().ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_q_head_norm: q_norm absent (use_qk_norm = {})",
            cfg.use_qk_norm
        )
    })?;
    let num_q_heads: u32 = u32::try_from(cfg.num_q_heads).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_q_head_norm: num_q_heads ({}) exceeds u32::MAX",
            cfg.num_q_heads
        )
    })?;
    dispatch_eagle3_head_norm(
        encoder,
        registry,
        device,
        q_proj_out,
        q_norm,
        cfg,
        seq_len,
        num_q_heads,
        "q_norm",
    )
}

/// Per-head RMSNorm on the K projection output.
///
/// Input: `[seq, num_kv_heads * head_dim]` F32 (k_proj output).
/// Output: `[seq, num_kv_heads, head_dim]` F32 normalized.
pub fn dispatch_eagle3_k_head_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    k_proj_out: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    if !cfg.use_qk_norm {
        return Err(anyhow!(
            "dispatch_eagle3_k_head_norm: cfg.use_qk_norm is false — orchestrator must check the gate before calling"
        ));
    }
    let k_norm = tensors.k_norm.as_ref().ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_k_head_norm: k_norm absent (use_qk_norm = {})",
            cfg.use_qk_norm
        )
    })?;
    let num_kv_heads: u32 = u32::try_from(cfg.num_kv_heads).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_k_head_norm: num_kv_heads ({}) exceeds u32::MAX",
            cfg.num_kv_heads
        )
    })?;
    dispatch_eagle3_head_norm(
        encoder,
        registry,
        device,
        k_proj_out,
        k_norm,
        cfg,
        seq_len,
        num_kv_heads,
        "k_norm",
    )
}

// ----------------------------------------------------------------
// Phase E4b.5b — RoPE on Q/K with tree-position support
// ----------------------------------------------------------------
//
// Per vLLM `llama_eagle3.py:112-115` the self-attn block is called
// with positions:
//
//     hidden_states = self.self_attn(positions=positions,
//                                    hidden_states=hidden_states)
//
// For dynamic tree decoding (Phase E4a), each tree node has a
// distinct absolute position. The caller computes these once per
// expansion step and passes them as a slice of `[u32]`. Linear-chain
// callers can pass `None` to get `base_pos..base_pos+seq_len`.
//
// We use the same NeoX-style RoPE primitive (`apply_imrope`) DFlash
// uses, with the plain-NeoX section layout `[rope_dim/2, 0, 0, 0]`.

/// Build the position buffer required by `apply_imrope`. The imrope
/// kernel expects 4 axes × `seq_len` int32 positions (one per
/// mrope-section), but plain NeoX RoPE puts all rotation in axis 0
/// so the other 3 axes are functionally ignored. We replicate the
/// same value to all 4 axes (matches DFlash's `build_dflash_pos_buf`).
fn build_eagle3_pos_buf(
    device: &MlxDevice,
    seq_len: u32,
    positions_override: Option<&[u32]>,
    base_pos: u32,
) -> Result<MlxBuffer> {
    let l = seq_len as usize;
    if let Some(p) = positions_override {
        if p.len() != l {
            return Err(anyhow!(
                "build_eagle3_pos_buf: positions_override len {} != seq_len {}",
                p.len(),
                seq_len
            ));
        }
    }
    let n_pos = 4 * l;
    let mut buf = device
        .alloc_buffer(n_pos * 4, DType::I32, vec![n_pos])
        .map_err(|e| anyhow!("alloc eagle3 rope pos_buf: {e}"))?;
    let slice = buf
        .as_mut_slice::<i32>()
        .map_err(|e| anyhow!("eagle3 rope pos_buf slice: {e}"))?;
    // Codex /cfa E4b.5b Major (2026-05-22): reject positions above
    // i32::MAX instead of silently saturating (saturation produces
    // wrong RoPE angles).
    let pos_values: Vec<i32> = if let Some(p) = positions_override {
        let mut out = Vec::with_capacity(p.len());
        for (i, &v) in p.iter().enumerate() {
            let iv = i32::try_from(v).map_err(|_| {
                anyhow!(
                    "build_eagle3_pos_buf: positions_override[{}] = {} exceeds i32::MAX (kernel uses signed i32 positions)",
                    i,
                    v
                )
            })?;
            out.push(iv);
        }
        out
    } else {
        let mut out = Vec::with_capacity(l);
        for i in 0..l {
            let v = (base_pos as i64).checked_add(i as i64).ok_or_else(|| {
                anyhow!(
                    "build_eagle3_pos_buf: base_pos ({}) + {} overflows i64",
                    base_pos,
                    i
                )
            })?;
            if v > (i32::MAX as i64) {
                return Err(anyhow!(
                    "build_eagle3_pos_buf: linear position {} (base_pos {} + offset {}) exceeds i32::MAX",
                    v,
                    base_pos,
                    i
                ));
            }
            out.push(v as i32);
        }
        out
    };
    for axis in 0..4 {
        let dst = &mut slice[axis * l..(axis + 1) * l];
        dst.copy_from_slice(&pos_values);
    }
    Ok(buf)
}

/// Apply NeoX-style RoPE to a per-head-normalized (or raw) Q or K
/// buffer.
///
/// # Arguments
///
/// * `qk_in`: `[seq_len * num_heads, head_dim]` F32 — post-head-norm
///   when `cfg.use_qk_norm`, post-projection-reshape otherwise.
/// * `seq_len`: number of token (or tree-node) positions in the input.
/// * `num_heads`: per-head count for this Q or K call.
/// * `positions_override`: when `Some`, per-position `u32` index used
///   for RoPE rotation — typically `base_pos + tree_depths[i]` for
///   dynamic-tree decoding. When `None`, falls back to linear
///   `base_pos..base_pos + seq_len`.
/// * `base_pos`: linear-chain base offset (used when
///   `positions_override = None`, ignored otherwise).
///
/// Returns `[seq_len * num_heads, head_dim]` F32 rotated buffer.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_eagle3_rope(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    qk_in: &MlxBuffer,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
    num_heads: u32,
    positions_override: Option<&[u32]>,
    base_pos: u32,
    label: &str,
) -> Result<MlxBuffer> {
    // Codex-validated boundary checks.
    if qk_in.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_rope ({}): qk_in dtype must be F32, got {:?}",
            label,
            qk_in.dtype()
        ));
    }
    if seq_len == 0 || num_heads == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_rope ({}): seq_len ({}) and num_heads ({}) must be > 0",
            label,
            seq_len,
            num_heads
        ));
    }
    let head_dim_usize = cfg.head_dim;
    let rope_dim_usize = cfg.rope_dim;
    let head_dim: u32 = u32::try_from(head_dim_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_rope ({}): head_dim ({}) exceeds u32::MAX",
            label,
            head_dim_usize
        )
    })?;
    let rope_dim: u32 = u32::try_from(rope_dim_usize).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_rope ({}): rope_dim ({}) exceeds u32::MAX",
            label,
            rope_dim_usize
        )
    })?;
    // Validate qk_in element count.
    let expected_elems = (seq_len as usize)
        .checked_mul(num_heads as usize)
        .and_then(|v| v.checked_mul(head_dim_usize))
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_rope ({}): seq * heads * head_dim overflows usize",
                label
            )
        })?;
    if expected_elems > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_rope ({}): expected_elems ({}) exceeds u32::MAX",
            label,
            expected_elems
        ));
    }
    if qk_in.element_count() != expected_elems {
        return Err(anyhow!(
            "dispatch_eagle3_rope ({}): qk_in has {} elements, expected {} (seq={} heads={} head_dim={})",
            label,
            qk_in.element_count(),
            expected_elems,
            seq_len,
            num_heads,
            head_dim
        ));
    }
    // Build positions buffer. Plain NeoX = all pairs in axis 0:
    // mrope_section[0] = rope_dim / 2; others = 0.
    let positions = build_eagle3_pos_buf(device, seq_len, positions_override, base_pos)?;
    let sections = [rope_dim / 2, 0, 0, 0];
    // Memory barrier so apply_imrope reads the just-written positions
    // and any upstream write to qk_in (e.g. head-norm output).
    encoder.memory_barrier();
    apply_imrope(
        encoder,
        registry,
        device,
        qk_in,
        &positions,
        seq_len,
        num_heads,
        head_dim,
        rope_dim,
        cfg.rope_theta,
        sections,
    )
    .with_context(|| format!("apply_imrope {label}"))
}

// ----------------------------------------------------------------
// Phase E4b.6 — tree attention dispatch (Phase E1 kernel integration)
// ----------------------------------------------------------------
//
// Wraps mlx-native's `tree_attention` (Phase E1) with Eagle3 config
// validation and buffer-shape contracts. The caller supplies Q/K/V
// already in head-outer layout (`[num_heads, q_seq_len, head_dim]` for
// Q; `[num_kv_heads, kv_capacity, head_dim]` for K/V) and a tree mask
// from `ExpandedTree::build_tree_mask` (Phase E4a).
//
// Layout note: Q/K/V projections in earlier sub-phases produce
// `[seq, num_heads * head_dim]` (seq-outer). A permute_021_f32 step
// is needed to feed this dispatch; the orchestrator (E4b.9 future)
// will own that step so this wrapper stays focused on the kernel
// surface.

/// Sentinel value for attended positions in the tree mask. Matches
/// `mlx_native::ops::tree_attention::TREE_MASK_ATTENDED` (0.0) so
/// callers don't need to depend on mlx-native to construct masks.
pub const EAGLE3_TREE_MASK_ATTENDED: f32 = 0.0;

/// Sentinel value for masked positions (-65504.0 = -MAXHALF; matches
/// the flash_attn_vec implicit-causal sentinel that tree_attention
/// chains through for early-exit on all-masked chunks).
pub const EAGLE3_TREE_MASK_MASKED: f32 = -65504.0;

/// Dispatch tree-aware self-attention.
///
/// # Arguments
/// * `q` — F32 `[num_q_heads, q_seq_len, head_dim]` (post-RoPE,
///   head-outer; caller must permute from `[seq, n_q, hd]` if upstream
///   primitives produced seq-outer).
/// * `k` — F32 or F16 `[num_kv_heads, kv_capacity, head_dim]`
///   (post-RoPE K cache; only first `q_seq_len` positions valid for
///   tree decoding).
/// * `v` — same dtype + shape as `k` (post-projection V cache).
/// * `tree_mask` — F32 `[q_seq_len, mask_stride]` from
///   `ExpandedTree::build_tree_mask` (Phase E4a). Cell `(i, j)`
///   is `EAGLE3_TREE_MASK_ATTENDED` (0.0) if tree-node `i` can
///   attend to KV position `j`, `EAGLE3_TREE_MASK_MASKED`
///   (-65504.0) otherwise.
/// * `kv_seq_len` — number of valid KV positions in `k` and `v`
///   (typically `prefix_len + q_seq_len` for tree decoding).
/// * `kv_capacity` — allocated capacity (stride between KV heads
///   in `k` / `v`; must be `>= kv_seq_len`).
/// * `mask_stride` — stride between tree mask rows (must be
///   `>= kv_seq_len`).
/// * `q_seq_len` — number of tree-node queries (tree.len()).
/// * `scale` — typically `1.0 / sqrt(head_dim)`.
///
/// Returns a freshly allocated F32 output buffer with layout
/// `[q_seq_len, num_q_heads, head_dim]` (query-outer, head-inner,
/// dim-innermost — see Phase E1 layout contract).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_eagle3_tree_attention(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    k: &MlxBuffer,
    v: &MlxBuffer,
    tree_mask: &MlxBuffer,
    cfg: &Eagle3DrafterConfig,
    q_seq_len: u32,
    kv_seq_len: u32,
    kv_capacity: u32,
    mask_stride: u32,
    scale: f32,
) -> Result<MlxBuffer> {
    // Codex-style validation patterns (preemptively applied).
    if q_seq_len == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_tree_attention: q_seq_len must be > 0"
        ));
    }
    if kv_seq_len == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_tree_attention: kv_seq_len must be > 0"
        ));
    }
    if kv_capacity < kv_seq_len {
        return Err(anyhow!(
            "dispatch_eagle3_tree_attention: kv_capacity ({}) must be >= kv_seq_len ({})",
            kv_capacity,
            kv_seq_len
        ));
    }
    if mask_stride < kv_seq_len {
        return Err(anyhow!(
            "dispatch_eagle3_tree_attention: mask_stride ({}) must be >= kv_seq_len ({})",
            mask_stride,
            kv_seq_len
        ));
    }
    if !scale.is_finite() {
        return Err(anyhow!(
            "dispatch_eagle3_tree_attention: scale ({}) must be finite",
            scale
        ));
    }

    let num_q_heads: u32 = u32::try_from(cfg.num_q_heads).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_tree_attention: num_q_heads ({}) exceeds u32::MAX",
            cfg.num_q_heads
        )
    })?;
    let num_kv_heads: u32 = u32::try_from(cfg.num_kv_heads).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_tree_attention: num_kv_heads ({}) exceeds u32::MAX",
            cfg.num_kv_heads
        )
    })?;
    let head_dim: u32 = u32::try_from(cfg.head_dim).map_err(|_| {
        anyhow!(
            "dispatch_eagle3_tree_attention: head_dim ({}) exceeds u32::MAX",
            cfg.head_dim
        )
    })?;

    // Output buffer allocation: [q_seq_len, num_q_heads, head_dim] F32.
    let out_elems = (q_seq_len as usize)
        .checked_mul(num_q_heads as usize)
        .and_then(|v| v.checked_mul(cfg.head_dim))
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_tree_attention: out elements (q={} * n_q={} * hd={}) overflows usize",
                q_seq_len,
                num_q_heads,
                cfg.head_dim
            )
        })?;
    if out_elems > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_tree_attention: out elements ({}) exceeds u32::MAX",
            out_elems
        ));
    }
    let out_bytes = out_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_tree_attention: out bytes ({} * 4) overflows usize",
                out_elems
            )
        })?;
    let output = device
        .alloc_buffer(
            out_bytes,
            DType::F32,
            vec![q_seq_len as usize, num_q_heads as usize, cfg.head_dim],
        )
        .map_err(|e| anyhow!("alloc tree_attention output: {e}"))?;

    // tmp buffer for the reduce pass: sized by mlx-native helper.
    let tmp_bytes = tree_attn_ops::tmp_buffer_bytes(num_q_heads, head_dim, q_seq_len);
    let tmp = device
        .alloc_buffer(tmp_bytes, DType::F32, vec![tmp_bytes / 4])
        .map_err(|e| anyhow!("alloc tree_attention tmp: {e}"))?;

    let params = TreeAttentionParams {
        num_heads: num_q_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        kv_capacity,
        scale,
        q_seq_len,
        mask_stride,
    };

    // Memory barrier: tree_attention reads Q, K, V, tree_mask that
    // were written by upstream dispatches (RoPE, projections, mask
    // upload) in the same encoder.
    encoder.memory_barrier();

    tree_attn_ops::tree_attention(
        encoder, registry, device, q, k, v, tree_mask, &output, &tmp, &params,
    )
    .context("tree_attention")?;

    Ok(output)
}

// ----------------------------------------------------------------
// Phase E4b.7 — O projection + residual add
// ----------------------------------------------------------------
//
// After tree_attention produces `[q_seq, num_q_heads, head_dim]`
// F32, the O projection maps it back to `[q_seq, hidden_size]` via
// the BF16 o_proj weight `[hidden_size, num_q_heads * head_dim]`.
// Per vLLM `llama_eagle3.py:117`, the residual stream then adds
// the pre-attention input back.
//
// Layout reuse: tree_attention's `[q_seq, num_q_heads, head_dim]`
// row-major flat IS equivalent to `[q_seq, num_q_heads * head_dim]`
// row-major flat (trailing dims contiguous) — no permute step needed
// to feed into apply_linear_projection_f32.

/// Dispatch the O projection from tree_attention output.
///
/// Input: `[q_seq, num_q_heads, head_dim]` F32 (tree_attention output;
/// also valid as `[q_seq, num_q_heads * head_dim]` since the trailing
/// dims are contiguous).
/// Weight: `[hidden_size, num_q_heads * head_dim]` BF16.
/// Optional bias: `[hidden_size]` F32 (gated by `attention_bias`).
/// Output: `[q_seq, hidden_size]` F32.
pub fn dispatch_eagle3_o_proj(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    attn_out: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    q_seq_len: u32,
) -> Result<MlxBuffer> {
    // Codex /cfa E4b.7 Major (2026-05-22): RAW barrier before reading
    // attn_out. In the chained orchestrator path, attn_out is
    // tree_attention's output (written by the prior kernel dispatch in
    // the same encoder). Without this barrier, the o_proj matmul could
    // read partially-written data. Mirrors the pattern from E4b.5a
    // (head_norm) and E4b.6 (tree_attention).
    encoder.memory_barrier();
    dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        attn_out,
        &tensors.o_proj,
        tensors.o_bias.as_ref(),
        q_seq_len,
        cfg.q_proj_out(), // input width = num_q_heads * head_dim
        cfg.hidden_size,  // output width = hidden_size
        "o_proj",
    )
}

/// Element-wise residual add: `out = a + b`. Both inputs must be F32
/// `[seq, hidden_size]` (same shape).
///
/// Allocates a fresh output buffer (vLLM keeps both `hidden_states`
/// and `residual` live for the next layer; allocating fresh avoids
/// the in-place R/W barrier needed for elementwise+matmul chains).
pub fn dispatch_eagle3_residual_add(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    a: &MlxBuffer,
    b: &MlxBuffer,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    if a.dtype() != DType::F32 || b.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_residual_add: inputs must be F32, got a={:?} b={:?}",
            a.dtype(),
            b.dtype()
        ));
    }
    if seq_len == 0 {
        return Err(anyhow!("dispatch_eagle3_residual_add: seq_len must be > 0"));
    }
    let hidden_usize = cfg.hidden_size;
    if hidden_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_residual_add: hidden_size must be > 0"
        ));
    }
    let n_elements = (seq_len as usize)
        .checked_mul(hidden_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_residual_add: seq_len ({}) * hidden_size ({}) overflows usize",
                seq_len,
                hidden_usize
            )
        })?;
    if n_elements > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_residual_add: n_elements ({}) exceeds u32::MAX",
            n_elements
        ));
    }
    if a.element_count() != n_elements {
        return Err(anyhow!(
            "dispatch_eagle3_residual_add: a has {} elements, expected {} (seq={} * hidden={})",
            a.element_count(),
            n_elements,
            seq_len,
            hidden_usize
        ));
    }
    if b.element_count() != n_elements {
        return Err(anyhow!(
            "dispatch_eagle3_residual_add: b has {} elements, expected {} (seq={} * hidden={})",
            b.element_count(),
            n_elements,
            seq_len,
            hidden_usize
        ));
    }
    let out_bytes = n_elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("dispatch_eagle3_residual_add: n_elements * 4 overflows usize"))?;
    let out = device
        .alloc_buffer(out_bytes, DType::F32, vec![seq_len as usize, hidden_usize])
        .map_err(|e| anyhow!("alloc residual_add output: {e}"))?;
    // Memory barrier: inputs may have been written by upstream
    // dispatches in the same encoder (o_proj writes a; pre-attn
    // residual may have been computed earlier).
    encoder.memory_barrier();
    elementwise_add(
        encoder,
        registry,
        device.metal_device(),
        a,
        b,
        &out,
        n_elements,
        DType::F32,
    )
    .map_err(|e| anyhow!("elementwise_add residual: {e}"))?;
    Ok(out)
}

// ----------------------------------------------------------------
// Phase E4b.8 — SwiGLU MLP: down(silu(gate(x)) * up(x))
// ----------------------------------------------------------------
//
// Per vLLM `llama_eagle3.py:120` `hidden_states = self.mlp(hidden_states)`.
// Standard Llama/Qwen SwiGLU MLP:
//   gate = gate_proj(x)        # [seq, intermediate]
//   up   = up_proj(x)          # [seq, intermediate]
//   act  = silu(gate) * up     # [seq, intermediate]
//   out  = down_proj(act)      # [seq, hidden]
//
// No bias on the MLP weights (standard for Llama/Qwen SwiGLU).

/// Dispatch the SwiGLU MLP block.
///
/// Input: `[seq, hidden_size]` F32 (post-attention-residual hidden).
/// Output: `[seq, hidden_size]` F32 (MLP output, ready for residual add).
pub fn dispatch_eagle3_mlp(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // Codex-validated boundary checks.
    if input.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_mlp: input dtype must be F32, got {:?}",
            input.dtype()
        ));
    }
    if seq_len == 0 {
        return Err(anyhow!("dispatch_eagle3_mlp: seq_len must be > 0"));
    }
    let hidden_usize = cfg.hidden_size;
    let inter_usize = cfg.intermediate_size;
    if hidden_usize == 0 || inter_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_mlp: hidden_size ({}) and intermediate_size ({}) must be > 0",
            hidden_usize,
            inter_usize
        ));
    }
    let expected_input_elems = (seq_len as usize)
        .checked_mul(hidden_usize)
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_mlp: seq_len ({}) * hidden_size ({}) overflows usize",
                seq_len,
                hidden_usize
            )
        })?;
    if input.element_count() != expected_input_elems {
        return Err(anyhow!(
            "dispatch_eagle3_mlp: input has {} elements, expected {} (seq={} * hidden={})",
            input.element_count(),
            expected_input_elems,
            seq_len,
            hidden_usize
        ));
    }
    // Memory barrier: input may be the residual add output from a
    // prior dispatch in the same encoder.
    encoder.memory_barrier();

    // 1. gate_proj(input) — [seq, hidden] → [seq, intermediate].
    let gate = dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        input,
        &tensors.mlp_gate,
        None, // no bias on standard SwiGLU
        seq_len,
        hidden_usize,
        inter_usize,
        "mlp_gate",
    )?;
    // 2. up_proj(input) — [seq, hidden] → [seq, intermediate].
    let up = dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        input,
        &tensors.mlp_up,
        None,
        seq_len,
        hidden_usize,
        inter_usize,
        "mlp_up",
    )?;

    // 3. silu(gate) * up → activated [seq, intermediate]. Both gate
    // and up were just written by the two prior matmuls — barrier.
    let n_h_usize = (seq_len as usize).checked_mul(inter_usize).ok_or_else(|| {
        anyhow!(
            "dispatch_eagle3_mlp: seq_len ({}) * intermediate ({}) overflows usize",
            seq_len,
            inter_usize
        )
    })?;
    if n_h_usize > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_mlp: silu_mul element count ({}) exceeds u32::MAX",
            n_h_usize
        ));
    }
    let n_h: u32 = n_h_usize as u32;
    let activated_bytes = n_h_usize
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("dispatch_eagle3_mlp: activated bytes overflow"))?;
    let activated = device
        .alloc_buffer(
            activated_bytes,
            DType::F32,
            vec![seq_len as usize, inter_usize],
        )
        .map_err(|e| anyhow!("alloc mlp activated: {e}"))?;
    let mut silu_params = device
        .alloc_buffer(4, DType::U32, vec![1])
        .map_err(|e| anyhow!("alloc mlp silu_params: {e}"))?;
    silu_params
        .as_mut_slice::<u32>()
        .map_err(|e| anyhow!("silu_params slice: {e}"))?[0] = n_h;
    encoder.memory_barrier(); // silu_mul reads gate + up
    dispatch_silu_mul(
        encoder,
        registry,
        device.metal_device(),
        &gate,
        &up,
        &activated,
        &silu_params,
        n_h,
    )
    .map_err(|e| anyhow!("dispatch_silu_mul: {e}"))?;

    // 4. down_proj(activated) — [seq, intermediate] → [seq, hidden].
    // dispatch_eagle3_projection_with_optional_bias inserts no
    // pre-matmul barrier; the silu_mul write to `activated` needs one.
    encoder.memory_barrier();
    dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        &activated,
        &tensors.mlp_down,
        None,
        seq_len,
        inter_usize,
        hidden_usize,
        "mlp_down",
    )
}

/// Run the full Eagle3 drafter forward chain (E4b.1-E4b.10b.2) on
/// the GPU. Allocates a fresh encoder, dispatches all 14 stages,
/// commits, downloads logits.
///
/// Inputs:
/// * `target_aux_gpu`: F32 `[seq_len, num_aux * target_hidden_size]`
///   — Eagle3HiddenCollector::concatenated_hidden uploaded to GPU.
/// * `embeds_gpu`: F32 `[seq_len, hidden_size]` — embed_tokens
///   lookup result for the draft path tokens.
/// * `seq_len`: 1 for incremental decode, > 1 for batched prefill.
/// * `base_pos`: linear RoPE base position. Tree-aware positions
///   require the lower-level dispatch_eagle3_rope.
///
/// Returns logits as a CPU `Vec<f32>` of shape `[seq_len, draft_vocab_size]`.
///
/// Phase E7 NOTE: at synthetic random-weight tiny-cfg shapes, the
/// 14-chained-BF16-matmul forward may underflow to all-zero logits.
/// Real trained EAGLE-3 weights preserve signal via learned
/// magnitudes; this is not a correctness bug in the chain itself
/// (composition + finiteness + determinism are all validated
/// at HEAD; see E4b.10b.2 test).
pub fn dispatch_eagle3_drafter_forward(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    target_aux_gpu: &MlxBuffer,
    embeds_gpu: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
    base_pos: u32,
) -> Result<Vec<f32>> {
    let mut enc = device
        .command_encoder()
        .map_err(|e| anyhow!("dispatch_eagle3_drafter_forward: encoder: {e}"))?;

    // 1. fc
    let fc_out = dispatch_eagle3_fc(
        &mut enc,
        registry,
        device,
        target_aux_gpu,
        tensors,
        cfg,
        seq_len,
    )?;
    // 2. embeds_normed
    let embeds_normed = dispatch_eagle3_input_layernorm(
        &mut enc, registry, device, embeds_gpu, tensors, cfg, seq_len,
    )?;
    // 3. hidden_normed. When norm_before_residual=true (RedHatAI Gemma4
    // checkpoint): residual = hidden_normed (the normed hidden). When false
    // (Qwen default): residual = fc_out (pre-norm). See vLLM
    // llama_eagle3.py:72-93 _norm_before_residual / _norm_after_residual.
    let hidden_normed =
        dispatch_eagle3_hidden_norm(&mut enc, registry, device, &fc_out, tensors, cfg, seq_len)?;
    let attn_residual_src: &MlxBuffer = if cfg.norm_before_residual {
        &hidden_normed
    } else {
        &fc_out
    };
    // 4. concat
    let concat = dispatch_eagle3_concat_2x_hidden(
        &mut enc,
        registry,
        device,
        &embeds_normed,
        &hidden_normed,
        cfg,
        seq_len,
    )?;
    // 5-7. Q/K/V projections
    let q = dispatch_eagle3_q_proj(&mut enc, registry, device, &concat, tensors, cfg, seq_len)?;
    let k = dispatch_eagle3_k_proj(&mut enc, registry, device, &concat, tensors, cfg, seq_len)?;
    let v = dispatch_eagle3_v_proj(&mut enc, registry, device, &concat, tensors, cfg, seq_len)?;
    // 8. Optional Q/K head-norm.
    let (q_normed, k_normed) = if cfg.use_qk_norm {
        let qn =
            dispatch_eagle3_q_head_norm(&mut enc, registry, device, &q, tensors, cfg, seq_len)?;
        let kn =
            dispatch_eagle3_k_head_norm(&mut enc, registry, device, &k, tensors, cfg, seq_len)?;
        (qn, kn)
    } else {
        (q, k)
    };
    // 9. RoPE on Q + K.
    let q_roped = dispatch_eagle3_rope(
        &mut enc,
        registry,
        device,
        &q_normed,
        cfg,
        seq_len,
        u32::try_from(cfg.num_q_heads).map_err(|_| anyhow!("num_q_heads overflow"))?,
        None,
        base_pos,
        "q_rope",
    )?;
    let k_roped = dispatch_eagle3_rope(
        &mut enc,
        registry,
        device,
        &k_normed,
        cfg,
        seq_len,
        u32::try_from(cfg.num_kv_heads).map_err(|_| anyhow!("num_kv_heads overflow"))?,
        None,
        base_pos,
        "k_rope",
    )?;
    // 10. Permute Q/K/V to head-outer.
    let q_perm = dispatch_eagle3_permute_seq_to_head_outer(
        &mut enc,
        registry,
        device,
        &q_roped,
        seq_len,
        u32::try_from(cfg.num_q_heads).map_err(|_| anyhow!("num_q_heads overflow"))?,
        cfg.head_dim,
        "q_permute",
    )?;
    let k_perm = dispatch_eagle3_permute_seq_to_head_outer(
        &mut enc,
        registry,
        device,
        &k_roped,
        seq_len,
        u32::try_from(cfg.num_kv_heads).map_err(|_| anyhow!("num_kv_heads overflow"))?,
        cfg.head_dim,
        "k_permute",
    )?;
    let v_perm = dispatch_eagle3_permute_seq_to_head_outer(
        &mut enc,
        registry,
        device,
        &v,
        seq_len,
        u32::try_from(cfg.num_kv_heads).map_err(|_| anyhow!("num_kv_heads overflow"))?,
        cfg.head_dim,
        "v_permute",
    )?;
    // 11. tree_attention with all-attended causal-equivalent mask.
    // For single-token decode (seq_len=1) the mask is just one row,
    // all attended. KV cache holds the new K/V freshly computed.
    let kv_seq_len = seq_len;
    let kv_capacity = seq_len;
    let mask_stride = kv_seq_len;
    let mask_elems = (seq_len as usize) * (mask_stride as usize);
    let mask_data = vec![EAGLE3_TREE_MASK_ATTENDED; mask_elems];
    let mut mask_gpu = device
        .alloc_buffer(
            mask_data.len() * 4,
            DType::F32,
            vec![seq_len as usize, mask_stride as usize],
        )
        .map_err(|e| anyhow!("alloc mask: {e}"))?;
    mask_gpu
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("mask slice: {e}"))?
        .copy_from_slice(&mask_data);
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let attn_out = dispatch_eagle3_tree_attention(
        &mut enc,
        registry,
        device,
        &q_perm,
        &k_perm,
        &v_perm,
        &mask_gpu,
        cfg,
        seq_len,
        kv_seq_len,
        kv_capacity,
        mask_stride,
        scale,
    )?;
    // 12. O + residual. Uses attn_residual_src which is hidden_normed when
    // norm_before_residual=true, or fc_out when norm_before_residual=false.
    let o_out =
        dispatch_eagle3_o_proj(&mut enc, registry, device, &attn_out, tensors, cfg, seq_len)?;
    let attn_residual = dispatch_eagle3_residual_add(
        &mut enc,
        registry,
        device,
        &o_out,
        attn_residual_src,
        cfg,
        seq_len,
    )?;
    // 13. post_attn_norm + MLP + residual.
    let post_attn_normed = dispatch_eagle3_post_attention_layernorm(
        &mut enc,
        registry,
        device,
        &attn_residual,
        tensors,
        cfg,
        seq_len,
    )?;
    let mlp_out = dispatch_eagle3_mlp(
        &mut enc,
        registry,
        device,
        &post_attn_normed,
        tensors,
        cfg,
        seq_len,
    )?;
    let final_residual = dispatch_eagle3_residual_add(
        &mut enc,
        registry,
        device,
        &mlp_out,
        &attn_residual,
        cfg,
        seq_len,
    )?;
    // 14. final_norm + lm_head.
    let final_normed = dispatch_eagle3_final_norm(
        &mut enc,
        registry,
        device,
        &final_residual,
        tensors,
        cfg,
        seq_len,
    )?;
    let logits = dispatch_eagle3_lm_head(
        &mut enc,
        registry,
        device,
        &final_normed,
        tensors,
        cfg,
        seq_len,
    )?;
    enc.commit_and_wait()
        .map_err(|e| anyhow!("dispatch_eagle3_drafter_forward: commit: {e}"))?;
    Ok(logits
        .as_slice::<f32>()
        .map_err(|e| anyhow!("logits slice: {e}"))?
        .to_vec())
}

// ----------------------------------------------------------------
// Phase E5b Step 2 — cache-aware drafter forward.
// ----------------------------------------------------------------
//
// Same 14-stage chain as `dispatch_eagle3_drafter_forward`, but
// integrates a `DrafterKvCache` so that ancestor K/V positions
// participate in `tree_attention`. This is the structural unlock
// for `max_depth > 1` tree decoding (lifts the deferred E4b.10b.3
// Major #1 path conditioning cap on `GpuDrafter::predict_topk`).
//
// ## Flow
//
// 1. **Encoder 1**: fc → norms → concat → Q/K/V → optional qk_norm →
//    RoPE → permute. Commit + wait so K_perm/V_perm host views are
//    valid for the cache append.
// 2. **CPU append**: gather per-head, per-position rows of
//    `[num_kv_heads, seq_len, head_dim]` K_perm and V_perm into the
//    cache slot at `cache.len()`. Apple unified memory makes this
//    an in-place mutation (no actual transfer).
// 3. **Encoder 2**: tree_attention reads directly from `cache.k_buf`
//    and `cache.v_buf` with `kv_seq_len = cache.len()` (ancestors +
//    just-appended new positions). Then o_proj → residual →
//    post_attn_norm → MLP → residual → final_norm → lm_head.
//
// ## Mask
//
// For the supported case `seq_len == 1` (single new tree node per
// call), the mask is `[1, cache.len()]` all attended — the new
// token can see every ancestor + itself. Multi-token batched
// expansion (`seq_len > 1`) requires a per-node mask reflecting
// the tree topology and is not supported in this primitive.
//
// ## RoPE positions
//
// The caller supplies `base_pos`. For tree decoding, `base_pos`
// should be the absolute KV position of the new node — equal to
// `target_prefix_len + depth_in_tree` of the new node. Siblings at
// the same depth share `base_pos`. The caller is responsible for
// this mapping; this primitive treats `base_pos` opaquely.
//
// ## Cache state on error
//
// If any step fails AFTER the cache append, the cache will have
// the new K/V already appended but the forward will return Err.
// Callers must either roll back the cache (via
// `rollback_to_accepted` with an index list that excludes the
// failed positions) or discard the cache and start fresh.

/// Run the full Eagle3 drafter forward chain with a persistent KV
/// cache. See module docs for flow + invariants.
///
/// Inputs:
/// * `cache`: `DrafterKvCache` whose `num_kv_heads`, `head_dim` must
///   match `cfg`. `cache.len() + seq_len <= cache.capacity` required.
///   New K/V is appended at positions `[cache.len(), cache.len()+seq_len)`.
/// * `seq_len`: must be `1` in this initial Step-2 implementation
///   (multi-token batched expansion deferred).
/// * `base_pos`: RoPE position for the new token(s). For tree
///   decode this is the absolute KV position of the new node.
/// * `mask_override`: optional `[seq_len, cache.len() + seq_len]` row-major
///   F32 attention mask. Values are passed to tree_attention via the
///   same `EAGLE3_TREE_MASK_ATTENDED` / `EAGLE3_TREE_MASK_BLOCKED`
///   sentinels. When `None`, builds an all-attended mask (sound only
///   for trees with no cross-branch cache state; see Phase E6 tree-mask
///   design). When `Some`, length must equal `seq_len * (cache.len()
///   + seq_len)` and the function trusts the caller to encode the
///   tree-aware attention scope.
///
/// Returns logits as a CPU `Vec<f32>` of shape `[seq_len, draft_vocab_size]`.
pub fn dispatch_eagle3_drafter_forward_with_kv_cache(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    target_aux_gpu: &MlxBuffer,
    embeds_gpu: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
    base_pos: u32,
    cache: &mut DrafterKvCache,
    mask_override: Option<&[f32]>,
) -> Result<Vec<f32>> {
    // ---- Validate cache shape vs cfg. ----
    if cache.num_kv_heads != cfg.num_kv_heads {
        return Err(anyhow!(
            "dispatch_eagle3_drafter_forward_with_kv_cache: cache.num_kv_heads ({}) != cfg.num_kv_heads ({})",
            cache.num_kv_heads,
            cfg.num_kv_heads
        ));
    }
    if cache.head_dim != cfg.head_dim {
        return Err(anyhow!(
            "dispatch_eagle3_drafter_forward_with_kv_cache: cache.head_dim ({}) != cfg.head_dim ({})",
            cache.head_dim,
            cfg.head_dim
        ));
    }
    if seq_len != 1 {
        return Err(anyhow!(
            "dispatch_eagle3_drafter_forward_with_kv_cache: seq_len must be 1 in Step-2 (got {})",
            seq_len
        ));
    }
    let s_usize = seq_len as usize;
    let post_len = cache
        .len()
        .checked_add(s_usize)
        .ok_or_else(|| anyhow!("cache len + seq_len overflows usize"))?;
    if post_len > cache.capacity {
        return Err(anyhow!(
            "dispatch_eagle3_drafter_forward_with_kv_cache: cache would overflow (len={} + seq_len={} > capacity={})",
            cache.len(),
            s_usize,
            cache.capacity
        ));
    }

    // ---- Encoder 1: compute Q/K/V for the new tokens. ----
    let mut enc1 = device
        .command_encoder()
        .map_err(|e| anyhow!("dispatch_eagle3_drafter_forward_with_kv_cache enc1: {e}"))?;

    let fc_out = dispatch_eagle3_fc(
        &mut enc1,
        registry,
        device,
        target_aux_gpu,
        tensors,
        cfg,
        seq_len,
    )?;
    let embeds_normed = dispatch_eagle3_input_layernorm(
        &mut enc1, registry, device, embeds_gpu, tensors, cfg, seq_len,
    )?;
    let hidden_normed =
        dispatch_eagle3_hidden_norm(&mut enc1, registry, device, &fc_out, tensors, cfg, seq_len)?;
    // attn_residual_src: norm_before_residual=true → normed hidden;
    // norm_before_residual=false → raw fc_out (Qwen default).
    let attn_residual_src_kv: &MlxBuffer = if cfg.norm_before_residual {
        &hidden_normed
    } else {
        &fc_out
    };
    let concat = dispatch_eagle3_concat_2x_hidden(
        &mut enc1,
        registry,
        device,
        &embeds_normed,
        &hidden_normed,
        cfg,
        seq_len,
    )?;
    let q = dispatch_eagle3_q_proj(&mut enc1, registry, device, &concat, tensors, cfg, seq_len)?;
    let k = dispatch_eagle3_k_proj(&mut enc1, registry, device, &concat, tensors, cfg, seq_len)?;
    let v = dispatch_eagle3_v_proj(&mut enc1, registry, device, &concat, tensors, cfg, seq_len)?;
    let (q_normed, k_normed) = if cfg.use_qk_norm {
        let qn =
            dispatch_eagle3_q_head_norm(&mut enc1, registry, device, &q, tensors, cfg, seq_len)?;
        let kn =
            dispatch_eagle3_k_head_norm(&mut enc1, registry, device, &k, tensors, cfg, seq_len)?;
        (qn, kn)
    } else {
        (q, k)
    };
    let q_roped = dispatch_eagle3_rope(
        &mut enc1,
        registry,
        device,
        &q_normed,
        cfg,
        seq_len,
        u32::try_from(cfg.num_q_heads).map_err(|_| anyhow!("num_q_heads overflow"))?,
        None,
        base_pos,
        "q_rope",
    )?;
    let k_roped = dispatch_eagle3_rope(
        &mut enc1,
        registry,
        device,
        &k_normed,
        cfg,
        seq_len,
        u32::try_from(cfg.num_kv_heads).map_err(|_| anyhow!("num_kv_heads overflow"))?,
        None,
        base_pos,
        "k_rope",
    )?;
    let q_perm = dispatch_eagle3_permute_seq_to_head_outer(
        &mut enc1,
        registry,
        device,
        &q_roped,
        seq_len,
        u32::try_from(cfg.num_q_heads).map_err(|_| anyhow!("num_q_heads overflow"))?,
        cfg.head_dim,
        "q_permute",
    )?;
    let k_perm = dispatch_eagle3_permute_seq_to_head_outer(
        &mut enc1,
        registry,
        device,
        &k_roped,
        seq_len,
        u32::try_from(cfg.num_kv_heads).map_err(|_| anyhow!("num_kv_heads overflow"))?,
        cfg.head_dim,
        "k_permute",
    )?;
    let v_perm = dispatch_eagle3_permute_seq_to_head_outer(
        &mut enc1,
        registry,
        device,
        &v,
        seq_len,
        u32::try_from(cfg.num_kv_heads).map_err(|_| anyhow!("num_kv_heads overflow"))?,
        cfg.head_dim,
        "v_permute",
    )?;

    enc1.commit_and_wait()
        .map_err(|e| anyhow!("dispatch_eagle3_drafter_forward_with_kv_cache enc1 commit: {e}"))?;

    // ---- CPU-side append: gather K_perm + V_perm into cache slots. ----
    //
    // K_perm shape: [num_kv_heads, seq_len, head_dim] flat row-major.
    // Cache.k_buf:  [num_kv_heads, capacity, head_dim] flat row-major.
    // For each new position p in 0..seq_len:
    //   for each head h:
    //     dst[h, cache.len()+p, :] = src[h, p, :]
    //
    // Use cache.append which validates row shape + bumps len. Builds
    // a [num_kv_heads * head_dim] row in row-major order matching the
    // append() contract.
    let num_kv_heads = cfg.num_kv_heads;
    let head_dim = cfg.head_dim;
    let row_elems = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| anyhow!("num_kv_heads * head_dim overflows usize"))?;
    // Pull slice views before the per-row loop; views remain valid
    // for the lifetime of the buffer.
    let k_perm_data: Vec<f32> = k_perm
        .as_slice::<f32>()
        .map_err(|e| anyhow!("k_perm slice: {e}"))?
        .to_vec();
    let v_perm_data: Vec<f32> = v_perm
        .as_slice::<f32>()
        .map_err(|e| anyhow!("v_perm slice: {e}"))?
        .to_vec();
    for p in 0..s_usize {
        let mut k_row = vec![0.0_f32; row_elems];
        let mut v_row = vec![0.0_f32; row_elems];
        for h in 0..num_kv_heads {
            let src_offset = h * s_usize * head_dim + p * head_dim;
            let dst_offset = h * head_dim;
            k_row[dst_offset..dst_offset + head_dim]
                .copy_from_slice(&k_perm_data[src_offset..src_offset + head_dim]);
            v_row[dst_offset..dst_offset + head_dim]
                .copy_from_slice(&v_perm_data[src_offset..src_offset + head_dim]);
        }
        cache
            .append(&k_row, &v_row)
            .with_context(|| format!("cache append at position {} of {}", p, s_usize))?;
    }

    // ---- Encoder 2: tree_attention from cache + rest of chain. ----
    let kv_seq_len = u32::try_from(cache.len())
        .map_err(|_| anyhow!("cache len {} exceeds u32::MAX", cache.len()))?;
    let kv_capacity = u32::try_from(cache.capacity)
        .map_err(|_| anyhow!("cache capacity {} exceeds u32::MAX", cache.capacity))?;

    let mut enc2 = device
        .command_encoder()
        .map_err(|e| anyhow!("dispatch_eagle3_drafter_forward_with_kv_cache enc2: {e}"))?;

    // Mask: [seq_len, kv_seq_len]. With mask_override Some, the
    // caller supplies a tree-aware mask (Phase E6); otherwise build
    // all-attended for the no-cross-branch case.
    let mask_stride = kv_seq_len;
    let mask_elems = s_usize
        .checked_mul(mask_stride as usize)
        .ok_or_else(|| anyhow!("mask seq_len * mask_stride overflows usize"))?;
    let mask_data = if let Some(m) = mask_override {
        if m.len() != mask_elems {
            return Err(anyhow!(
                "dispatch_eagle3_drafter_forward_with_kv_cache: mask_override has {} elements, \
                 expected {} (seq_len {} * (cache.len()+seq_len) {})",
                m.len(),
                mask_elems,
                s_usize,
                mask_stride
            ));
        }
        m.to_vec()
    } else {
        vec![EAGLE3_TREE_MASK_ATTENDED; mask_elems]
    };
    let mask_bytes = mask_data
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("mask bytes overflows usize"))?;
    let mut mask_gpu = device
        .alloc_buffer(mask_bytes, DType::F32, vec![s_usize, mask_stride as usize])
        .map_err(|e| anyhow!("alloc mask: {e}"))?;
    mask_gpu
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("mask slice: {e}"))?
        .copy_from_slice(&mask_data);

    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let attn_out = dispatch_eagle3_tree_attention(
        &mut enc2,
        registry,
        device,
        &q_perm,
        &cache.k_buf,
        &cache.v_buf,
        &mask_gpu,
        cfg,
        seq_len,
        kv_seq_len,
        kv_capacity,
        mask_stride,
        scale,
    )?;
    let o_out = dispatch_eagle3_o_proj(
        &mut enc2, registry, device, &attn_out, tensors, cfg, seq_len,
    )?;
    let attn_residual = dispatch_eagle3_residual_add(
        &mut enc2,
        registry,
        device,
        &o_out,
        attn_residual_src_kv,
        cfg,
        seq_len,
    )?;
    let post_attn_normed = dispatch_eagle3_post_attention_layernorm(
        &mut enc2,
        registry,
        device,
        &attn_residual,
        tensors,
        cfg,
        seq_len,
    )?;
    let mlp_out = dispatch_eagle3_mlp(
        &mut enc2,
        registry,
        device,
        &post_attn_normed,
        tensors,
        cfg,
        seq_len,
    )?;
    let final_residual = dispatch_eagle3_residual_add(
        &mut enc2,
        registry,
        device,
        &mlp_out,
        &attn_residual,
        cfg,
        seq_len,
    )?;
    let final_normed = dispatch_eagle3_final_norm(
        &mut enc2,
        registry,
        device,
        &final_residual,
        tensors,
        cfg,
        seq_len,
    )?;
    let logits = dispatch_eagle3_lm_head(
        &mut enc2,
        registry,
        device,
        &final_normed,
        tensors,
        cfg,
        seq_len,
    )?;
    enc2.commit_and_wait()
        .map_err(|e| anyhow!("dispatch_eagle3_drafter_forward_with_kv_cache enc2 commit: {e}"))?;

    Ok(logits
        .as_slice::<f32>()
        .map_err(|e| anyhow!("logits slice: {e}"))?
        .to_vec())
}

/// Apply `post_attention_layernorm` (the layer-internal RMSNorm
/// applied between attention residual and MLP).
///
/// Input: `[seq, hidden_size]` F32 (typically the attention residual
/// `o_out + hidden_normed` from E4b.7).
/// Output: `[seq, hidden_size]` F32 normalized, ready for MLP.
pub fn dispatch_eagle3_post_attention_layernorm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    attn_residual: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // RAW barrier: attn_residual is the output of E4b.7's
    // dispatch_eagle3_residual_add, written in the same encoder.
    encoder.memory_barrier();
    dispatch_eagle3_rms_norm_seq_x_hidden(
        encoder,
        registry,
        device,
        attn_residual,
        &tensors.post_attention_layernorm,
        cfg,
        seq_len,
        "post_attention_layernorm",
    )
}

// ----------------------------------------------------------------
// Phase E4b.10b.1 — Q/K/V permute glue (seq-outer → head-outer)
// ----------------------------------------------------------------
//
// E4b.4 Q/K/V projections produce buffers in `[seq, num_heads,
// head_dim]` row-major flat layout (seq-outer; equivalent to
// `[seq, num_heads * head_dim]` since trailing dims contiguous).
// E4b.6 `tree_attention` expects head-outer `[num_heads, seq,
// head_dim]` (the kernel reads `Q[(iq2 * q_l + iq1) * DK + d]` =
// `Q[heads-major, queries-minor, dim-innermost]`).
//
// Wraps mlx-native's `permute_021_f32` to bridge the two layouts.
// The kernel name reflects the underlying primitive: dim_b ↔ dim_a
// swap of a 3D tensor `[A, B, C]` → `[B, A, C]`. For Q with
// `[seq, n_q, hd]` this gives `[n_q, seq, hd]` — exactly what
// tree_attention expects.

/// Permute Q from `[seq, num_q_heads, head_dim]` to
/// `[num_q_heads, seq, head_dim]`. Same shape for K (with
/// num_kv_heads) and V.
///
/// # Arguments
/// * `seq_outer`: F32 input `[seq * num_heads * head_dim]` flat.
/// * `seq_len`, `num_heads`, `head_dim`: layout dims of input.
///
/// Returns a freshly allocated F32 buffer in head-outer layout.
pub fn dispatch_eagle3_permute_seq_to_head_outer(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    seq_outer: &MlxBuffer,
    seq_len: u32,
    num_heads: u32,
    head_dim_usize: usize,
    label: &str,
) -> Result<MlxBuffer> {
    if seq_outer.dtype() != DType::F32 {
        return Err(anyhow!(
            "dispatch_eagle3_permute_seq_to_head_outer ({}): input dtype must be F32, got {:?}",
            label,
            seq_outer.dtype()
        ));
    }
    if seq_len == 0 || num_heads == 0 || head_dim_usize == 0 {
        return Err(anyhow!(
            "dispatch_eagle3_permute_seq_to_head_outer ({}): all dims must be > 0 (seq={}, heads={}, hd={})",
            label, seq_len, num_heads, head_dim_usize
        ));
    }
    let total_elems = (seq_len as usize)
        .checked_mul(num_heads as usize)
        .and_then(|v| v.checked_mul(head_dim_usize))
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_permute_seq_to_head_outer ({}): seq * heads * head_dim overflows usize",
                label
            )
        })?;
    if total_elems > (u32::MAX as usize) {
        return Err(anyhow!(
            "dispatch_eagle3_permute_seq_to_head_outer ({}): total elements ({}) exceeds u32::MAX",
            label,
            total_elems
        ));
    }
    if seq_outer.element_count() != total_elems {
        return Err(anyhow!(
            "dispatch_eagle3_permute_seq_to_head_outer ({}): input has {} elements, expected {} (seq={} * heads={} * hd={})",
            label, seq_outer.element_count(), total_elems, seq_len, num_heads, head_dim_usize
        ));
    }
    let total_bytes = total_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_permute_seq_to_head_outer ({}): byte size overflows usize",
                label
            )
        })?;
    let out = device
        .alloc_buffer(
            total_bytes,
            DType::F32,
            vec![num_heads as usize, seq_len as usize, head_dim_usize],
        )
        .map_err(|e| anyhow!("alloc {label} permute output: {e}"))?;
    // RAW barrier: input may have been written by the prior dispatch
    // (Q/K/V projection or head-norm) in the same encoder.
    encoder.memory_barrier();
    permute_021_f32(
        encoder,
        registry,
        device.metal_device(),
        seq_outer,
        &out,
        seq_len as usize,
        num_heads as usize,
        head_dim_usize,
    )
    .map_err(|e| anyhow!("permute_021_f32 {label}: {e}"))?;
    Ok(out)
}

// ----------------------------------------------------------------
// Phase E4b.9 — final norm + lm_head (logits projection)
// ----------------------------------------------------------------
//
// Per vLLM `llama_eagle3.py:218-221`:
//
//     hidden_states, _ = self.norm(hidden_states, residual)
//     # ... (returns hidden_states, aux_output)
//
// and `Eagle3LlamaForCausalLM::compute_logits` at line 363-385 uses
// `self.lm_head` (a separate ParallelLMHead) by default, or shares
// with embed_tokens when `tie_lm_head = true`.

/// Apply the model-level final RMSNorm before lm_head.
///
/// Input: `[seq, hidden_size]` F32 (typically the final residual
/// stream value, post-MLP + post-residual-add).
/// Output: `[seq, hidden_size]` F32 normalized.
pub fn dispatch_eagle3_final_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    final_residual: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // Codex /cfa E4b.9 Major (2026-05-22): RAW barrier before reading
    // final_residual. In the orchestrator path, final_residual is the
    // post-MLP-residual-add buffer (written by E4b.7's
    // dispatch_eagle3_residual_add in the same encoder). Without this
    // barrier the final_norm kernel could read partially-written data.
    // Same pattern as E4b.4/E4b.5a/E4b.6/E4b.7 (5th time now).
    encoder.memory_barrier();
    dispatch_eagle3_rms_norm_seq_x_hidden(
        encoder,
        registry,
        device,
        final_residual,
        &tensors.norm,
        cfg,
        seq_len,
        "final_norm",
    )
}

/// Apply the lm_head linear projection to produce per-token logits.
///
/// Input: `[seq, hidden_size]` F32 (post-final-norm).
/// Output: `[seq, draft_vocab_size]` F32 logits.
///
/// When `cfg.tie_lm_head = true`, the drafter shares its embed_tokens
/// weight with lm_head. The embed_tokens table has shape
/// `[vocab_size, hidden_size]`, which used as `lm_head` projects to
/// `vocab_size` outputs (NOT `draft_vocab_size`). When the published
/// config sets `draft_vocab_size < vocab_size`, tying requires a
/// separate `lm_head.weight` of shape `[draft_vocab_size, hidden_size]`
/// — that's why most EAGLE-3 checkpoints don't tie. We surface this
/// constraint as a clear error rather than silently producing
/// vocab_size-wide logits.
pub fn dispatch_eagle3_lm_head(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    normed_hidden: &MlxBuffer,
    tensors: &Eagle3DrafterTensors,
    cfg: &Eagle3DrafterConfig,
    seq_len: u32,
) -> Result<MlxBuffer> {
    // Memory barrier: normed_hidden is the output of final_norm
    // (written in the same encoder).
    encoder.memory_barrier();
    let (weight, out_features) = if cfg.tie_lm_head {
        // Tied: use embed_tokens as the projection weight.
        let emb = tensors.embed_tokens.as_ref().ok_or_else(|| {
            anyhow!(
                "dispatch_eagle3_lm_head: tie_lm_head=true requires embed_tokens, but has_own_embed_tokens=false (drafter shares target embeddings — caller must supply the target's embedding table)"
            )
        })?;
        if cfg.draft_vocab_size != cfg.vocab_size {
            return Err(anyhow!(
                "dispatch_eagle3_lm_head: tie_lm_head=true requires draft_vocab_size ({}) == vocab_size ({}); use a separate lm_head.weight for fast-vocab-projection",
                cfg.draft_vocab_size,
                cfg.vocab_size,
            ));
        }
        (emb, cfg.vocab_size)
    } else {
        let lh = tensors.lm_head.as_ref().ok_or_else(|| {
            anyhow!("dispatch_eagle3_lm_head: tie_lm_head=false requires lm_head tensor")
        })?;
        (lh, cfg.draft_vocab_size)
    };
    dispatch_eagle3_projection_with_optional_bias(
        encoder,
        registry,
        device,
        normed_hidden,
        weight,
        None, // lm_head has no bias
        seq_len,
        cfg.hidden_size,
        out_features,
        "lm_head",
    )
}
