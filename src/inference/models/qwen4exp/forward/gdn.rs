//! Qwen4 grouped-value DeltaNet. Only the reduced checkpoint has head widths
//! outside the published grouped_delta kernels' contract.

use super::*;
use mlx_native::ops::grouped_delta as gd;

mod reduced;

pub(super) fn apply(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let gated = match b.h {
        2048 if measure::enabled(measure::ROWS) => return single::delta(b, x),
        2048 => native(b, x)?,
        16 => reduced::gated(b, x)?,
        h => anyhow::bail!("unsupported Qwen4 DeltaNet width {h}"),
    };
    b.linear("ssm_out.weight", &gated)
}

fn native(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let (dev, d, t) = (b.device, b.dtype, b.tokens.len());
    let rows = gd::Rows::full(t as u32);
    let project = |name: &str, shape: &[usize]| upload(dev, d, shape, &b.linear(name, x)?);
    let input = project("attn_qkv.weight", &[t, 8192])?;
    let z = project("attn_gate.weight", &[t * 32, 128])?;
    let logits = project("ssm_beta.weight", &[t, 32])?;
    let alpha = project("ssm_alpha.weight", &[t, 32])?;

    let conv = Component::Convolution(b.layer);
    let recurrent = Component::Recurrent(b.layer);
    let history = upload_bytes(dev, d, &[8192, 4], b.cache.read(conv)?)?;
    let next_history = empty(dev, d, &[8192, 4])?;
    let initial = upload_bytes(dev, DType::F32, &[32, 128, 128], b.cache.read(recurrent)?)?;
    let state = empty(dev, DType::F32, &[32, 128, 128])?;
    let qkv = empty(dev, d, &[t, 8192])?;
    let log_decay = empty(dev, DType::F32, &[t, 32])?;
    let beta = empty(dev, DType::F32, &[t, 32])?;
    let core = empty(dev, d, &[t, 32, 128])?;
    let gated = empty(dev, d, &[t * 32, 128])?;
    let weights = b.weights;
    let taps = weights
        .get("ssm_conv1d.weight")?
        .with_shape(vec![8192, 4])?;
    let mut enc = dev.command_encoder()?;
    gd::dispatch_causal_conv(
        &mut enc,
        b.registry,
        dev,
        rows,
        gd::CausalConv {
            input: &input,
            weight: &taps,
            ple_gated: None,
            history: &history,
            next_history: &next_history,
            output: &qkv,
        },
    )?;
    gd::dispatch_delta_gates(
        &mut enc,
        b.registry,
        dev,
        rows,
        gd::DeltaGates {
            a: &alpha,
            b: &logits,
            a_log: weights.get("ssm_a")?,
            dt_bias: weights.get("ssm_dt.bias")?,
            log_decay: &log_decay,
            beta: &beta,
        },
    )?;
    enc.memory_barrier();
    gd::dispatch_delta_scan(
        &mut enc,
        b.registry,
        dev,
        rows,
        gd::DeltaScan {
            qkv: gd::Qkv::Packed(&qkv),
            log_decay: &log_decay,
            beta: &beta,
            initial: &initial,
            state: &state,
            output: &core,
            capture: None,
        },
    )?;
    enc.memory_barrier();
    gd::dispatch_output_gate(
        &mut enc,
        b.registry,
        dev,
        &core.with_shape(vec![t * 32, 128])?,
        &z,
        weights.get("ssm_norm.weight")?,
        &gated,
    )?;
    enc.commit_and_wait()?;
    b.update_bytes(conv, bytes(&next_history)?)?;
    b.update_bytes(recurrent, bytes(&state)?)?;
    floats(&gated)
}
