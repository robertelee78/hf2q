//! Qwen4 grouped-value DeltaNet. Only the reduced checkpoint has head widths
//! outside the published grouped_delta kernels' contract.

use super::*;
use mlx_native::{
    ops::grouped_delta::{
        self as gd,
        single::{Kernels, Projection},
    },
    CommandEncoder,
    DType::{BF16, F32},
    MlxBuffer as B,
};

mod reduced;

pub(super) fn apply(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let gated = match b.h {
        2048 if b.dtype == DType::BF16 => return single::wide::delta(b, x),
        16 => reduced::gated(b, x)?,
        h => anyhow::bail!("unsupported Qwen4 DeltaNet width {h}"),
    };
    b.linear("ssm_out.weight", &gated)
}

pub(super) struct Delta {
    input: B,
    z: B,
    alpha: B,
    logits: B,
    history: B,
    pub(super) next: B,
    initial: B,
    pub(super) state: B,
    qkv: B,
    decay: B,
    beta: B,
    core: B,
    gated: B,
}

impl Delta {
    pub(super) fn new(d: &MlxDevice, t: usize) -> Result<Self> {
        let row = |n| empty(d, BF16, &[t, n]);
        Ok(Self {
            input: row(8192)?,
            z: row(4096)?,
            alpha: row(32)?,
            logits: row(32)?,
            history: empty(d, BF16, &[8192, 4])?,
            next: empty(d, BF16, &[8192, 4])?,
            initial: empty(d, F32, &[32, 128, 128])?,
            state: empty(d, F32, &[32, 128, 128])?,
            qkv: row(8192)?,
            decay: empty(d, F32, &[t, 32])?,
            beta: empty(d, F32, &[t, 32])?,
            core: empty(d, BF16, &[t, 32, 128])?,
            gated: row(4096)?,
        })
    }

    pub(super) fn encode(
        &mut self,
        b: &mut Block<'_>,
        enc: &mut CommandEncoder,
        k: &Kernels,
        x: &B,
        out: &B,
    ) -> Result<()> {
        let dev = b.device;
        let w = b.weights;
        let t = x.shape()[0];
        let rows = gd::Rows::full(t as u32);
        let siblings = [
            ("attn_qkv.weight", &self.input),
            ("attn_gate.weight", &self.z),
            ("ssm_beta.weight", &self.logits),
            ("ssm_alpha.weight", &self.alpha),
        ];
        // The two short grids have a full 2048-wide dependency chain.
        // Issue them before, not behind, the large independent projections.
        let order = if t == 1 { [2, 3, 0, 1] } else { [0, 1, 2, 3] };
        for i in order {
            let (key, dst) = siblings[i];
            if i == 0 {
                w.exact(key)
                    .context(Refusal::Artifact)?
                    .project(enc, dev, x, dst)?;
                continue;
            }
            k.project_ordered(
                enc,
                dev,
                w.get(key)?,
                x,
                dst,
                if t == 1 {
                    Projection::BroadcastTwo
                } else {
                    Projection::Standard
                },
            )?;
        }
        let committed = b.cache.read(Component::Convolution(b.layer))?;
        let dst = self.history.as_logical_mut_slice::<u8>()?;
        if committed.is_empty() {
            dst.fill(0);
        } else {
            ensure!(committed.len() == dst.len(), Refusal::History);
            dst.copy_from_slice(committed);
        }
        enc.memory_barrier();
        gd::dispatch_causal_conv(
            enc,
            b.registry,
            dev,
            rows,
            gd::CausalConv {
                input: &self.input,
                weight: &w.get("ssm_conv1d.weight")?.with_shape(vec![8192, 4])?,
                ple_gated: None,
                history: &self.history,
                next_history: &self.next,
                output: &self.qkv,
            },
        )?;
        gd::dispatch_delta_gates(
            enc,
            b.registry,
            dev,
            rows,
            gd::DeltaGates {
                a: &self.alpha,
                b: &self.logits,
                a_log: w.get("ssm_a")?,
                dt_bias: w.get("ssm_dt.bias")?,
                log_decay: &self.decay,
                beta: &self.beta,
            },
        )?;
        enc.memory_barrier();
        b.history.cache.scan_row(
            b.layer,
            enc,
            b.registry,
            dev,
            &mut self.initial,
            super::super::cache::ScanRow {
                qkv: &self.qkv,
                log_decay: &self.decay,
                beta: &self.beta,
                state: &self.state,
                output: &self.core,
            },
        )?;
        enc.memory_barrier();
        gd::dispatch_output_gate(
            enc,
            b.registry,
            dev,
            &self.core.with_shape(vec![t * 32, 128])?,
            &self.z.with_shape(vec![t * 32, 128])?,
            w.get("ssm_norm.weight")?,
            &self.gated.with_shape(vec![t * 32, 128])?,
        )?;
        enc.memory_barrier();
        k.project_ordered(
            enc,
            dev,
            w.get("ssm_out.weight")?,
            &self.gated,
            out,
            if t == 1 {
                Projection::BroadcastFour
            } else {
                Projection::Standard
            },
        )?;
        Ok(())
    }
}
