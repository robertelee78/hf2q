//! Stored-format embedding gather for Gemma input activations.

use crate::serve::forward_mlx_shared::MlxQWeight;
use anyhow::Result;
use mlx_native::{MlxBuffer, MlxDevice};

/// Gather stored embedding rows and apply Gemma's sqrt(hidden) scale.
#[allow(clippy::too_many_arguments)]
pub fn encode_embedding_rows(
    session: &mut mlx_native::GraphSession<'_>,
    registry: &mut mlx_native::KernelRegistry,
    device: &MlxDevice,
    weight: &MlxQWeight,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: usize,
) -> Result<()> {
    crate::inference::native_codecs::gather_embedding(
        session.encoder_mut(),
        registry,
        device,
        weight.info.ggml_dtype,
        &weight.buffer,
        [weight.info.rows, weight.info.cols],
        token_ids,
        output,
        n_tokens,
        mlx_native::ops::ActivationPrecision::F32,
    )?;
    session.track_dispatch(&[&weight.buffer, token_ids], &[output]);
    Ok(())
}

/// Gather stored embedding rows and apply Gemma's model-input scale.
#[allow(clippy::too_many_arguments)]
pub fn encode_embedding(
    session: &mut mlx_native::GraphSession<'_>,
    registry: &mut mlx_native::KernelRegistry,
    device: &MlxDevice,
    weight: &MlxQWeight,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: usize,
) -> Result<()> {
    encode_embedding_rows(
        session, registry, device, weight, token_ids, output, n_tokens,
    )?;
    session.barrier_between(&[output], &[output]);
    mlx_native::ops::elementwise::scalar_mul_f32(
        session.encoder_mut(),
        registry,
        device.metal_device(),
        output,
        output,
        n_tokens * weight.info.cols,
        (weight.info.cols as f32).sqrt(),
    )?;
    session.track_dispatch(&[output], &[output]);
    Ok(())
}
