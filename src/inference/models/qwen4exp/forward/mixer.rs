use super::*;
use mlx_native::ops::grouped_delta::{self as gd, Rows};

/// The final collapse has its own trained read and no branch to inject.
pub(super) fn read<S>(b: &mut Block<'_, S>, site: &str, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let w = b.weights;
    let (norm, down, up, inject) = match site {
        "attn" => (
            w.get("hc_attn_norm.weight")?,
            w.get("hc_attn_down.weight")?,
            w.get("hc_attn_up.weight")?,
            Some(w.get("hc_attn_inject.weight")?),
        ),
        "ffn" => (
            w.get("hc_ffn_norm.weight")?,
            w.get("hc_ffn_down.weight")?,
            w.get("hc_ffn_up.weight")?,
            Some(w.get("hc_ffn_inject.weight")?),
        ),
        "output" => (
            w.get("output_hc_norm.weight")?,
            w.get("output_hc_down.weight")?,
            w.get("output_hc_up.weight")?,
            None,
        ),
        _ => anyhow::bail!("unknown Qwen4 mixer site {site}"),
    };
    let (dev, d, t) = (b.device, b.dtype, x.len() / (4 * b.h));
    let shape = [t, 4 * b.h];
    let input = upload(dev, d, &shape, x)?;
    let normalized = empty(dev, d, &shape)?;
    let low = empty(dev, d, &[t, down.shape()[0]])?;
    let mixed = empty(dev, d, &[t, b.h])?;
    let coeff = inject.map(|_| empty(dev, d, &[t, 4])).transpose()?;
    let mut enc = dev.command_encoder()?;
    gd::dispatch_residual_read(
        &mut enc,
        b.registry,
        dev,
        Rows::full(t as u32),
        gd::ResidualRead {
            input: &input,
            norm,
            down,
            up,
            injection: inject.zip(coeff.as_ref()),
            normalized: &normalized,
            low: &low,
            mixed: &mixed,
        },
    )?;
    enc.commit_and_wait()?;
    let injection = coeff.as_ref().map(floats).transpose()?.unwrap_or_default();
    Ok((floats(&mixed)?, injection))
}

/// Inject into the original four streams, not their normalized read scratch.
pub(super) fn write<S>(
    b: &mut Block<'_, S>,
    x: &[f32],
    branch: &[f32],
    inject: &[f32],
) -> Result<Vec<f32>> {
    let (dev, d, t) = (b.device, b.dtype, x.len() / (4 * b.h));
    let shape = [t, 4 * b.h];
    let original = upload(dev, d, &shape, x)?;
    let injection = upload(dev, d, &[t, 4], inject)?;
    let branch = upload(dev, d, &[t, b.h], branch)?;
    let out = empty(dev, d, &shape)?;
    let mut enc = dev.command_encoder()?;
    gd::dispatch_residual_write(
        &mut enc,
        b.registry,
        dev,
        Rows::full(t as u32),
        &original,
        &injection,
        &branch,
        &out,
    )?;
    enc.commit_and_wait()?;
    floats(&out)
}

/// Return the additive contribution and the exact pre-convolution rows for L1.
pub(super) fn ple(b: &mut Block<'_>, x: &[f32], ngrams: &[f32]) -> Result<(Vec<f32>, MlxBuffer)> {
    let (dev, d, t) = (b.device, b.dtype, b.tokens.len());
    let shape = [t, 4 * b.h];
    let key = upload(dev, d, &shape, &b.linear("ple_key.weight", ngrams)?)?;
    let value = upload(dev, d, &[t, b.h], &b.linear("ple_value.weight", ngrams)?)?;
    let enc = dev.command_encoder()?;
    gated_conv(b, x, &key, &value, enc)
}

/// Both projections consume the exact same PLE BF16 vector. Keep the input
/// alive through the convolution's completion; only the result and L1 state
/// ever cross back to the caller.
pub(super) fn ple_pair(
    b: &mut Block<'_>,
    x: &[f32],
    ngrams: &[u8],
) -> Result<(Vec<f32>, MlxBuffer)> {
    let t = b.tokens.len();
    let dev = b.device;
    let input = upload_bytes(dev, b.dtype, &[t, 2048], ngrams)?;
    let key = empty(dev, b.dtype, &[t, 8192])?;
    let value = empty(dev, b.dtype, &[t, 2048])?;
    let mut enc = dev.command_encoder()?;
    let ops = gd::single::Kernels::new(dev, b.registry)?;
    ops.project(&mut enc, dev, b.weight("ple_key.weight")?, &input, &key)?;
    ops.project(&mut enc, dev, b.weight("ple_value.weight")?, &input, &value)?;
    enc.memory_barrier();
    gated_conv(b, x, &key, &value, enc)
}

fn gated_conv(
    b: &mut Block<'_>,
    x: &[f32],
    key: &MlxBuffer,
    value: &MlxBuffer,
    mut enc: mlx_native::CommandEncoder,
) -> Result<(Vec<f32>, MlxBuffer)> {
    let (dev, d, t) = (b.device, b.dtype, b.tokens.len());
    let shape = [t, 4 * b.h];
    let query = upload(dev, d, &shape, x)?;
    let gated = empty(dev, d, &shape)?;
    let normalized = empty(dev, d, &shape)?;
    let out = empty(dev, d, &shape)?;
    // Four taps at dilation three need nine prior positions per channel.
    let tail = [4 * b.h, 9];
    let history = upload_bytes(dev, d, &tail, b.cache.read(Component::PleConvolution)?)?;
    // Native convolution requires a disjoint destination. Only L1 publishes
    // history, rolled from `normalized` at the accepted transaction boundary.
    let next_history = empty(dev, d, &tail)?;
    let w = b.weights;
    let rows = Rows::full(t as u32);
    gd::dispatch_ple_gate(
        &mut enc,
        b.registry,
        dev,
        rows,
        gd::PleGate {
            key,
            query: &query,
            value,
            norm_key: w.get("ple_norm_key.weight")?,
            norm_query: w.get("ple_norm_query.weight")?,
            norm_conv: w.get("ple_norm_conv.weight")?,
            gated: &gated,
            normalized: &normalized,
        },
    )?;
    enc.memory_barrier();
    gd::dispatch_causal_conv(
        &mut enc,
        b.registry,
        dev,
        rows,
        gd::CausalConv {
            input: &normalized,
            weight: w.get("ple_conv1d.weight")?,
            ple_gated: Some(&gated),
            history: &history,
            next_history: &next_history,
            output: &out,
        },
    )?;
    enc.commit_and_wait()?;
    if b.observer.is_some() && b.h == 2048 {
        b.capture("ple.history", &floats(&next_history)?);
    }
    Ok((floats(&out)?, normalized))
}
