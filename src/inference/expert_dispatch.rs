//! Storage-aware native expert-ID dispatch.
//!
//! GGUF scalar stacks use mlx-native's native F32/F16/BF16 primitive while
//! block-quantized stacks retain the established GGML routes.  The plain
//! entry points keep the flattened `(n_tokens, top_k)` contract (one shared
//! activation row per token); the `_slotted` entry point reads one
//! activation row per `(token, slot)` pair.

use anyhow::{Context, Result};
use mlx_native::{
    DType, DenseMatmulIdInputLayout, DenseMatmulIdMultiplicity, DenseMatmulIdParams,
    DenseMatmulIdRoute, GgmlQuantizedMatmulIdParams, GgmlType, GraphSession, KernelRegistry,
    MlxBuffer, MlxDevice,
};

fn scalar_dtype(ggml_type: GgmlType) -> Option<DType> {
    match ggml_type {
        GgmlType::F32 => Some(DType::F32),
        GgmlType::F16 => Some(DType::F16),
        GgmlType::BF16 => Some(DType::BF16),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_scalar(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    expert_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &GgmlQuantizedMatmulIdParams,
    input_layout: DenseMatmulIdInputLayout,
) -> Result<bool> {
    let Some(expected_dtype) = scalar_dtype(params.ggml_type) else {
        return Ok(false);
    };
    anyhow::ensure!(
        weight.dtype() == expected_dtype,
        "native scalar expert stack declares {:?} but its buffer dtype is {}",
        params.ggml_type,
        weight.dtype()
    );
    let scalar_params = DenseMatmulIdParams {
        m: params.n_tokens,
        n: params.n,
        k: params.k,
        top_k: params.top_k,
        n_experts: params.n_experts,
        expert_stride_bytes: params.expert_stride,
        input_layout,
        id_multiplicity: DenseMatmulIdMultiplicity::MayRepeat,
        route: DenseMatmulIdRoute::Direct,
    };
    mlx_native::dense_matmul_id(
        session.encoder_mut(),
        registry,
        device,
        weight,
        input,
        expert_ids,
        output,
        None,
        &scalar_params,
    )
    .context("native scalar expert-ID matmul")?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_expert_matmul_id(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    expert_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<()> {
    if dispatch_scalar(
        session,
        registry,
        device,
        input,
        weight,
        expert_ids,
        output,
        params,
        DenseMatmulIdInputLayout::SharedPerToken,
    )? {
        return Ok(());
    }
    session
        .quantized_matmul_id_ggml(registry, device, input, weight, expert_ids, output, params)
        .context("block-quantized expert-ID matmul")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_expert_matmul_id_mv(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    expert_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<()> {
    if dispatch_scalar(
        session,
        registry,
        device,
        input,
        weight,
        expert_ids,
        output,
        params,
        DenseMatmulIdInputLayout::SharedPerToken,
    )? {
        return Ok(());
    }
    session
        .quantized_matmul_id_ggml_mv(registry, device, input, weight, expert_ids, output, params)
        .context("block-quantized expert-ID matvec")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_expert_matmul_id_pooled(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    expert_ids: &MlxBuffer,
    output: &MlxBuffer,
    scratch: &mut mlx_native::IdMmScratch,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<()> {
    if dispatch_scalar(
        session,
        registry,
        device,
        input,
        weight,
        expert_ids,
        output,
        params,
        DenseMatmulIdInputLayout::SharedPerToken,
    )? {
        return Ok(());
    }
    session
        .quantized_matmul_id_ggml_pooled(
            registry, device, input, weight, expert_ids, output, scratch, params,
        )
        .context("pooled block-quantized expert-ID matmul")
}

/// Slotted expert-ID matmul: `input` is `[n_tokens, top_k, K]`, one row per
/// `(token, slot)`, and the output is `[n_tokens, top_k, N]`. Bitwise equal
/// to the flattened call over `n_tokens·top_k` rows with `top_k = 1`
/// (ADR-063 Q4-GEMMA-PREFILL-MOE §3.2). Block-quantized stacks require the
/// `mm_id` route (`n_tokens > MM_ID_ROUTING_THRESHOLD`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_expert_matmul_id_pooled_slotted(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    expert_ids: &MlxBuffer,
    output: &MlxBuffer,
    scratch: &mut mlx_native::IdMmScratch,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<()> {
    if dispatch_scalar(
        session,
        registry,
        device,
        input,
        weight,
        expert_ids,
        output,
        params,
        DenseMatmulIdInputLayout::Slotted,
    )? {
        return Ok(());
    }
    session
        .quantized_matmul_id_ggml_pooled_slotted(
            registry, device, input, weight, expert_ids, output, scratch, params,
        )
        .context("pooled slotted block-quantized expert-ID matmul")
}

/// Slotted expert-ID matmul that reuses the routing schedule the previous
/// pooled `mm_id` call (same ids, `n_tokens`, `top_k`, `n_experts`, encoder)
/// left in `scratch` (ADR-063 Q4-GEMMA-PREFILL-MOE P2b). Block-quantized
/// stacks only: a scalar stack never builds a schedule. mlx-native refuses a
/// mismatched key before encoding; the error propagates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_expert_matmul_id_pooled_slotted_reusing_schedule(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    expert_ids: &MlxBuffer,
    output: &MlxBuffer,
    scratch: &mut mlx_native::IdMmScratch,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<()> {
    anyhow::ensure!(
        scalar_dtype(params.ggml_type).is_none(),
        "scalar {:?} expert stacks build no reusable mm_id schedule",
        params.ggml_type
    );
    session
        .quantized_matmul_id_ggml_pooled_slotted_reusing_schedule(
            registry, device, input, weight, expert_ids, output, scratch, params,
        )
        .context("pooled slotted block-quantized expert-ID matmul (reused schedule)")
}

/// True for block-quantized expert stacks (the GGML `mm_id` route, which
/// writes the pooled schedule), false for scalar GGUF stacks.
pub(crate) fn writes_pooled_schedule(ggml_type: GgmlType) -> bool {
    scalar_dtype(ggml_type).is_none()
}
