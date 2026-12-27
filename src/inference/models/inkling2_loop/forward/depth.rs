//! Depth control for prompt tiles. The ordered
//! vector primitive projects the controller weights without an intervening
//! BF16 rounding; only the learned RMS output rounds through BF16.
use super::*;

pub(super) const QKV_NORMS: [&str; 3] = [
    "q_input_norm.weight",
    "k_input_norm.weight",
    "v_input_norm.weight",
];
pub(super) const DOWN: [&str; 4] = [
    "loop_attn_down.weight",
    "loop_k_down.weight",
    "loop_v_down.weight",
    "loop_mlp_down.weight",
];
pub(super) const FORGET_GAIN: [&str; 8] = [
    "loop_attn_forget.weight",
    "loop_attn_gain.weight",
    "loop_k_forget.weight",
    "loop_k_gain.weight",
    "loop_v_forget.weight",
    "loop_v_gain.weight",
    "loop_mlp_forget.weight",
    "loop_mlp_gain.weight",
];

/// Nothing clears a flag: a tile with one fails and gives up its buffers.
fn flagged(status: Option<&MlxBuffer>) -> Result<bool> {
    Ok(match status {
        Some(status) => status.as_slice::<u32>()?[0] != 0,
        None => false,
    })
}

/// The narrow kernels write statistics for the host to scan. The wide ones test
/// what they read and write themselves.
enum Checks {
    Stats(MlxBuffer),
    Status(MlxBuffer),
}

// Query-major planes keep every token of a stream contiguous for the
// learned gates. Only the active prefix belongs to this half-visit.
struct Mix {
    values: MlxBuffer,
    rows: usize,
    used: usize,
    pairs: usize,
    checks: Checks,
}

impl Mix {
    fn new(d: &MlxDevice, rows: usize, queries: usize, sources: usize, wide: bool) -> Result<Self> {
        Ok(Self {
            values: alloc(d, DType::F32, &[queries * rows, WIDTH])?,
            rows,
            used: 0,
            pairs: 0,
            checks: if wide {
                Checks::Status(alloc(d, DType::U32, &[1])?)
            } else {
                Checks::Stats(alloc(d, DType::F32, &[queries * rows, 2 * sources])?)
            },
        })
    }
    fn planes(&mut self) -> impl Iterator<Item = experts::Plane<'_>> {
        let stats = match &mut self.checks {
            Checks::Stats(stats) => Some((stats, false)),
            Checks::Status(_) => None,
        };
        [(&mut self.values, false)].into_iter().chain(stats)
    }
    fn status(&self) -> Option<&MlxBuffer> {
        match &self.checks {
            Checks::Stats(_) => None,
            Checks::Status(status) => Some(status),
        }
    }
    fn plane(&self, i: usize) -> Result<MlxBuffer> {
        let n = self.rows * WIDTH;
        Ok(self
            .values
            .slice_view((4 * i * n) as u64, n)
            .with_shape(vec![self.rows, WIDTH])?)
    }
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        ctl: &state::ordered::gate::Controller,
        sources: &[&MlxBuffer],
        query: &MlxBuffer,
    ) -> Result<()> {
        self.used = query.element_count() / WIDTH * self.rows;
        self.pairs = self.used * sources.len();
        let Checks::Stats(stats) = &self.checks else {
            anyhow::bail!("a wide blend has its own kernels")
        };
        let stats = stats
            .slice_view(0, self.pairs * 2)
            .with_shape(vec![self.used, 2 * sources.len()])?;
        let dest = self
            .values
            .slice_view(0, self.used * WIDTH)
            .with_shape(vec![self.used, WIDTH])?;
        Ok(ctl.chain_mix(e, r, d, sources, query, &stats, &dest)?)
    }
    fn check_stats(&self) -> Result<()> {
        let stats = match &self.checks {
            Checks::Stats(stats) => stats,
            Checks::Status(_) => {
                ensure!(!flagged(self.status())?, "nonfinite prompt blend");
                return Ok(());
            }
        };
        for pair in stats.as_logical_slice::<f32>()?[..2 * self.pairs].chunks_exact(2) {
            ensure!(
                pair[0] > 0. && pair[0].is_finite() && pair[1].is_finite(),
                "invalid prompt depth statistics"
            );
        }
        Ok(())
    }
    fn check(&self) -> Result<()> {
        self.check_stats()?;
        if self.status().is_some() {
            return Ok(());
        }
        sequence::finite(
            "prompt mix",
            &self.values.as_logical_slice::<f32>()?[..self.used * WIDTH],
        )
    }
}

// Exactly the mixes emitted by this half-visit. A previous pass can leave
// arbitrary data in every other plane.
#[derive(Clone, Copy)]
pub(super) struct Mixes<'a> {
    depth: Option<&'a Mix>,
    messages: Option<&'a Mix>,
}

impl Mixes<'_> {
    pub(super) fn check(self, values_checked: bool) -> Result<()> {
        for mix in [self.depth, self.messages].into_iter().flatten() {
            if values_checked {
                mix.check_stats()?;
            } else {
                mix.check()?;
            }
        }
        Ok(())
    }

    pub(super) fn encode_check(
        self,
        batch: state::Batch,
        e: &mut mlx_native::CommandEncoder,
        o: &mut Ops<'_>,
        follow: &Follow,
    ) -> Result<()> {
        batch.dispatch_prompt_check(
            e,
            &mut o.registry.borrow_mut(),
            o.device,
            &follow.residual,
            &follow.mix.values,
            self.depth.map(|x| (&x.values, x.used / x.rows)),
            self.messages.map(|x| &x.values),
            o.scratch.status(),
        )?;
        Ok(())
    }
}

pub(super) struct Gates {
    depth: Mix,
    messages: Mix,
    paths: [Gate; 3],
}

pub(super) struct Gate {
    pair: MlxBuffer,
    mid: MlxBuffer,
    forget: MlxBuffer,
    gain: MlxBuffer,
    pub(super) result: MlxBuffer,
    gated: bool,
    // Set by the wide kernels themselves, which need no separate scan.
    status: Option<MlxBuffer>,
}
impl Gate {
    fn new(d: &MlxDevice, rows: usize, wide: bool) -> Result<Gate> {
        Ok(Gate {
            pair: wide::padded(d, DType::F32, &[rows, 2 * WIDTH])?,
            mid: wide::padded(d, DType::F32, &[rows, 64])?,
            forget: alloc(d, DType::F32, &[rows, WIDTH])?,
            gain: alloc(d, DType::F32, &[rows, WIDTH])?,
            result: wide::padded(d, DType::BF16, &[rows, WIDTH])?,
            gated: false,
            status: wide.then(|| alloc(d, DType::U32, &[1])).transpose()?,
        })
    }
    fn planes(&mut self) -> [experts::Plane<'_>; 5] {
        [
            (&mut self.pair, true),
            (&mut self.mid, true),
            (&mut self.forget, false),
            (&mut self.gain, false),
            (&mut self.result, true),
        ]
    }
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        ctl: &state::ordered::gate::Controller,
        w: &Weights,
        x: &MlxBuffer,
        gamma: &MlxBuffer,
        i: usize,
        msg: Option<&MlxBuffer>,
    ) -> Result<()> {
        self.gated = msg.is_some();
        if let Some(message) = msg {
            ctl.tile(
                e,
                r,
                d,
                x,
                message,
                &self.pair,
                &self.mid,
                &self.forget,
                &self.gain,
                gamma,
                w.get(DOWN[i])?,
                w.get(FORGET_GAIN[2 * i])?,
                w.get(FORGET_GAIN[2 * i + 1])?,
                &self.result,
            )?;
        } else {
            ctl.chain_norm(e, r, d, x, gamma, &self.result)?;
        }

        Ok(())
    }

    /// As the wide kernels run it, with the blend and the message it reads.
    fn wide<'a>(
        &'a self,
        w: &'a Weights,
        i: usize,
        [state, message]: [MlxBuffer; 2],
        gamma: &'a MlxBuffer,
    ) -> Result<wide::Gate<'a>> {
        Ok(wide::Gate {
            state,
            message,
            pair: &self.pair,
            mid: &self.mid,
            forget: &self.forget,
            gain: &self.gain,
            weights: [
                w.get(DOWN[i])?,
                w.get(FORGET_GAIN[2 * i])?,
                w.get(FORGET_GAIN[2 * i + 1])?,
            ],
            gamma,
            dest: &self.result,
            status: self.status.as_ref().context("narrow prompt gate")?,
        })
    }

    // A separate GPU scan loses to the vectorized host check on short tiles.
    // The existing half-visit fence also drains this check on longer prompts.
    pub(super) fn device_check(&self) -> bool {
        self.gated && self.status.is_none() && self.result.shape()[0] >= 60
    }
    pub(super) fn encode_check(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        status: &MlxBuffer,
    ) -> Result<()> {
        state::ordered::gate::dispatch_gate_check(
            e,
            r,
            d,
            &self.pair,
            &self.mid,
            &self.forget,
            &self.gain,
            &self.result,
            status,
        )?;
        Ok(())
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.status.is_some() && !flagged(self.status.as_ref())? {
            return Ok(());
        }
        if self.gated {
            for buf in [&self.pair, &self.mid, &self.forget, &self.gain] {
                sequence::finite("prompt controller", buf.as_logical_slice()?)?;
            }
        }
        ensure!(
            sequence::finite_bf16(self.result.as_logical_slice()?),
            "nonfinite prompt blend"
        );
        ensure!(
            self.status.is_none(),
            "Inkling gate validation disagrees with host"
        );
        Ok(())
    }
}

/// The input of the experts, by the wide kernels.
#[allow(clippy::too_many_arguments)]
fn wide_experts(
    e: &mut mlx_native::CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    w: &Weights,
    sources: &[&MlxBuffer],
    message: Option<&MlxBuffer>,
    mix: &Mix,
    gate: &mut Gate,
) -> Result<()> {
    gate.gated = message.is_some();
    // Without a message the kernel ends with the learned norm of the gate.
    let status = match message {
        Some(_) => mix.status(),
        None => gate.status.as_ref(),
    };
    let stack = wide::Stack {
        sources,
        query: w.get("ffn_depth_query")?,
        status: status.context("narrow prompt blend")?,
    };
    let gamma = w.get("ffn_norm.weight")?;
    let Some(message) = message else {
        return wide::plain(e, r, d, stack, &[gamma], &[&gate.result]);
    };
    wide::after(e, r, d, stack, message, &mix.values, &gate.pair)?;
    let inputs = [mix.plane(0)?, message.clone()];
    wide::gates(e, r, d, &[gate.wide(w, 3, inputs, gamma)?])
}

// The FFN can consume the fourth message before the attention fence.
// Keep both mixes and all checked gate intermediates distinct until then.
pub(super) struct Follow {
    mix: Mix,
    pub(super) gate: Gate,
    pub(super) residual: MlxBuffer,
}
impl Follow {
    pub(super) fn new(d: &MlxDevice, n: usize, wide: bool) -> Result<Self> {
        Ok(Self {
            mix: Mix::new(d, n, 1, 5, wide)?,
            gate: Gate::new(d, n, wide)?,
            residual: alloc(d, DType::F32, &[n, WIDTH])?,
        })
    }
    /// Use the front of every plane for a tile of `rows` rows.
    pub(super) fn planes(&mut self, rows: usize) -> impl Iterator<Item = experts::Plane<'_>> {
        self.mix.rows = rows;
        let planes = self.mix.planes().into_iter().chain(self.gate.planes());
        planes.chain([(&mut self.residual, false)])
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        o: &Ops<'_>,
        ctl: &state::ordered::gate::Controller,
        w: &Weights,
        blocks: &[MlxBuffer],
        live: &MlxBuffer,
        message: Option<&MlxBuffer>,
    ) -> Result<&MlxBuffer> {
        let d = o.device;
        let r = &mut *o.registry.borrow_mut();
        let mut planes = [&self.residual; 5];
        for (dst, src) in planes.iter_mut().zip(blocks) {
            *dst = src;
        }
        // At a boundary the incoming live plane is also the next saved
        // block. Bind it directly; every lane still owns its host copy.
        let mut n = blocks.len();
        if w.physical() % 6 == 0 {
            planes[n] = live;
            n += 1;
        }
        let sources = &planes[..=n];
        if self.mix.status().is_some() {
            wide_experts(e, r, d, w, sources, message, &self.mix, &mut self.gate)?;
            return Ok(&self.gate.result);
        }
        self.mix
            .encode(e, r, d, ctl, sources, w.get("ffn_depth_query")?)?;
        self.gate.encode(
            e,
            r,
            d,
            ctl,
            w,
            &self.mix.plane(0)?,
            w.get("ffn_norm.weight")?,
            3,
            message,
        )?;
        Ok(&self.gate.result)
    }
    pub(super) fn check_stats(&self) -> Result<()> {
        self.mix.check_stats()
    }
    /// For visits that were not checked one by one.
    pub(super) fn flagged(&self) -> Result<bool> {
        Ok(flagged(self.mix.status())? || flagged(self.gate.status.as_ref())?)
    }
    pub(super) fn check_mix(&self) -> Result<()> {
        self.mix.check()
    }
}

impl Gates {
    /// For visits that were not checked one by one.
    pub(super) fn flagged(&self) -> Result<bool> {
        let paths = self.paths.iter().map(|gate| gate.status.as_ref());
        for status in paths.chain([self.depth.status()]) {
            if flagged(status)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn ffn_message(&self) -> Result<MlxBuffer> {
        self.messages.plane(3)
    }

    pub(super) fn new(d: &MlxDevice, rows: usize, wide: bool) -> Result<Self> {
        let gate = || Gate::new(d, rows, wide);
        Ok(Self {
            depth: Mix::new(d, rows, 3, 5, wide)?,
            // The wide kernel reports a bad message in the status of `depth`.
            messages: Mix::new(d, rows, 4, 2, wide)?,
            paths: [gate()?, gate()?, gate()?],
        })
    }

    /// Use the front of every plane for a tile of `rows` rows.
    pub(super) fn planes(&mut self, rows: usize) -> impl Iterator<Item = experts::Plane<'_>> {
        let mixes = [&mut self.depth, &mut self.messages];
        let mixes = mixes.into_iter().flat_map(move |mix| {
            mix.rows = rows;
            mix.planes()
        });
        mixes.chain(self.paths.iter_mut().flat_map(Gate::planes))
    }

    /// Returns how many paths this half visit has.
    #[allow(clippy::too_many_arguments)]
    fn encode_wide(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w: &Weights,
        v: Visit,
        blocks: &[MlxBuffer],
        live: &MlxBuffer,
        bank: &[MlxBuffer],
        ffn: bool,
    ) -> Result<usize> {
        let gated = v.pass > 1;
        let sources: Vec<_> = blocks.iter().chain([live]).collect();
        if ffn {
            let message = gated.then(|| self.messages.plane(3)).transpose()?;
            let gate = &mut self.paths[0];
            wide_experts(e, r, d, w, &sources, message.as_ref(), &self.depth, gate)?;
            return Ok(1);
        }
        let count = if gated || v.global { 3 } else { 1 };
        let gammas = (0..count).map(|j| {
            w.get(if v.global {
                QKV_NORMS[j]
            } else {
                "attn_norm.weight"
            })
        });
        let gammas = gammas.collect::<Result<Vec<_>, _>>()?;
        for path in &mut self.paths[..count] {
            path.gated = gated;
        }
        let paths = &self.paths[..count];
        if blocks.is_empty() {
            ensure!(count == 1, "missing depth stack");
            let status = paths[0].status.as_ref().context("narrow prompt gate")?;
            wide::norm(e, r, d, live, gammas[0], &paths[0].result, status)?;
            return Ok(count);
        }
        let stack = wide::Stack {
            sources: &sources,
            query: w.get("attn_depth_query")?,
            status: self.depth.status().context("narrow prompt blend")?,
        };
        let [q, k, value] = &self.paths;
        if !gated {
            let dests = [&q.result, &k.result, &value.result];
            wide::plain(e, r, d, stack, &gammas, &dests[..count])?;
            return Ok(count);
        }
        let [a, b] = bank else {
            anyhow::bail!("missing prompt message bank")
        };
        let query = w.get("message_query")?;
        let planes = [&self.depth.values, &self.messages.values];
        let pairs = [&q.pair, &k.pair, &value.pair];
        wide::fore(e, r, d, stack, [a, b], query, planes, pairs)?;
        let gates = (0..count).map(|j| {
            let state = self.depth.plane(if v.global { j } else { 0 })?;
            let inputs = [state, self.messages.plane(j)?];
            paths[j].wide(w, j, inputs, gammas[j])
        });
        wide::gates(e, r, d, &gates.collect::<Result<Vec<_>>>()?)?;
        Ok(count)
    }

    // Message four is consumed by FFN, potentially after a scheduler yield.
    // Do not reuse its plane when overwriting the attention depth mix.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        o: &Ops<'_>,
        ctl: &state::ordered::gate::Controller,
        w: &Weights,
        v: Visit,
        blocks: &[MlxBuffer],
        live: &MlxBuffer,
        bank: &[MlxBuffer],
        ffn: bool,
    ) -> Result<(&[Gate], mlx_native::CommandEncoder, Mixes<'_>)> {
        let d = o.device;
        let mut e = d.command_encoder()?;
        let r = &mut *o.registry.borrow_mut();
        let gated = v.pass > 1;
        if self.depth.status().is_some() {
            let count = self.encode_wide(&mut e, r, d, w, v, blocks, live, bank, ffn)?;
            let mixes = Mixes {
                depth: Some(&self.depth),
                messages: None,
            };
            return Ok((&self.paths[..count], e, mixes));
        }
        if !ffn && gated {
            let [a, b] = bank else {
                anyhow::bail!("missing prompt message bank")
            };
            self.messages
                .encode(&mut e, r, d, ctl, &[a, b], w.get("message_query")?)?;
        }
        if !blocks.is_empty() {
            let mut planes = [live; 5];
            for (dst, src) in planes.iter_mut().zip(blocks) {
                *dst = src;
            }
            let q = if ffn {
                "ffn_depth_query"
            } else {
                "attn_depth_query"
            };
            self.depth
                .encode(&mut e, r, d, ctl, &planes[..=blocks.len()], w.get(q)?)?;
        }
        let count = if !ffn && (gated || v.global) { 3 } else { 1 };
        let paths = &mut self.paths[..count];
        for (j, path) in paths.iter_mut().enumerate() {
            let mixed;
            let x = if blocks.is_empty() {
                live
            } else {
                mixed = self.depth.plane(if !ffn && v.global { j } else { 0 })?;
                &mixed
            };
            let gamma = w.get(if ffn {
                "ffn_norm.weight"
            } else if v.global {
                QKV_NORMS[j]
            } else {
                "attn_norm.weight"
            })?;
            let i = if ffn { 3 } else { j };
            let message = gated.then(|| self.messages.plane(i)).transpose()?;
            path.encode(&mut e, r, d, ctl, w, x, gamma, i, message.as_ref())?;
        }
        let mixes = Mixes {
            depth: (!blocks.is_empty()).then_some(&self.depth),
            messages: (!ffn && gated).then_some(&self.messages),
        };
        Ok((paths, e, mixes))
    }
}
