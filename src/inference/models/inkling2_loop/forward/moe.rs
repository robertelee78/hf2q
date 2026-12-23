//! Ordered target MoE for one row or an active cohort. Only the reduced test geometry uses decoded weights.
use super::*;
use experts::{K, S};
use profile::{EXPERTS, MID};

fn sorted_ids(ids: &[u32]) -> Result<[u32; S]> {
    let mut sorted: [u32; S] = ids.try_into()?;
    sorted.sort_unstable();
    ensure!(
        sorted[S - 1] < EXPERTS as u32 && sorted.windows(2).all(|w| w[0] != w[1]),
        "invalid C3 expert route"
    );
    Ok(sorted)
}

// The router reports score order. W13 and the second activation plane
// store rows in ascending logical expert order, not score rank.
pub(super) fn mx_rows(
    w: &experts::Workspace,
    mut row: impl FnMut(usize, u32, &[u8], &[u8]) -> Result<()>,
) -> Result<[u32; S]> {
    let ids = sorted_ids(w.ids.as_logical_slice()?)?;
    let codes = w.second.codes.as_logical_slice::<u8>()?;
    let scales = w.second.scales.as_logical_slice::<u8>()?;
    ensure!(
        codes.len() == S * MID && scales.len() == S * MID / 32 && w.second.outer.is_none(),
        "invalid C3 MXFP8 activation geometry"
    );
    for (i, &id) in ids.iter().enumerate() {
        row(
            i,
            id,
            &codes[i * MID..(i + 1) * MID],
            &scales[i * MID / 32..(i + 1) * MID / 32],
        )?;
    }
    Ok(ids)
}

pub(super) fn decode_mx(dst: &mut [f32], codes: &[u8], scales: &[u8]) {
    for (j, x) in dst[..MID].iter_mut().enumerate() {
        *x = e4(codes[j]) * mx_scale(scales[j / 32]);
    }
    dst[MID..].fill(0.0);
}

#[cfg(test)]
mod imatrix;

#[cfg(test)]
pub(super) use experts::fixture::synthetic;

#[derive(Default)]
pub(super) struct Scratch(Option<Native>);

struct Native {
    depth: Option<DepthWork>,
    nv: Option<experts::Workspace>,
    mx: Option<experts::Workspace>,
    public: Option<experts::public::Workspace>,
    input: MlxBuffer,
    status: MlxBuffer,
}
impl Native {
    fn source(&mut self, d: &MlxDevice, layer: &experts::Layer) -> Result<()> {
        let space = if layer.is_nv() {
            &mut self.nv
        } else {
            &mut self.mx
        };
        if space.is_none() {
            let stride = self.input.shape()[0] as u32;
            let physical = if layer.is_nv() { 0 } else { 20 };
            let bytes = experts::Workspace::bytes(physical, stride, &[stride])?;
            *space = Some(experts::Workspace::new(
                d,
                physical,
                stride,
                &[stride],
                bytes,
            )?);
        }
        Ok(())
    }

    fn public(&mut self, d: &MlxDevice) -> Result<()> {
        if self.public.is_none() {
            let stride = self.input.shape()[0] as u32;
            let bytes = experts::public::Workspace::bytes(stride, &[stride])?;
            self.public = Some(experts::public::Workspace::new(
                d,
                stride,
                &[stride],
                bytes,
            )?);
        }
        Ok(())
    }
}
impl Scratch {
    pub(super) fn status(&mut self) -> Result<&mut MlxBuffer> {
        Ok(&mut self
            .0
            .as_mut()
            .context("missing native MoE scratch")?
            .status)
    }

    pub(super) fn chain(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w: &Weights,
        input: &MlxBuffer,
        status: &MlxBuffer,
        raw: &mut MlxBuffer,
    ) -> Result<()> {
        let s = self.0.as_mut().context("missing native MoE scratch")?;
        if let Some(layer) = &w.public_expert {
            s.public(d)?;
            let space = s.public.as_mut().context("missing public MoE scratch")?;
            space.encode(e, r, d, layer, 1, &[1], input, status)?;
            std::mem::swap(&mut space.accumulated, raw);
            return Ok(());
        }
        let layer = w.expert.as_ref().context("missing expert")?;
        s.source(d, layer)?;
        let space = if layer.is_nv() { &mut s.nv } else { &mut s.mx }
            .as_mut()
            .context("missing source MoE scratch")?;
        space.encode(e, r, d, layer, 1, &[1], input, status, false)?;
        std::mem::swap(&mut space.accumulated, raw);
        Ok(())
    }
    pub(super) fn new(device: &MlxDevice, width: usize) -> Result<Self> {
        #[cfg(test)]
        if width == 32 {
            return Ok(Self(None));
        }
        ensure!(width == K, "unsupported Inkling MoE width {width}");
        let mut result = Self::allocate(device, 1)?;
        result
            .0
            .as_mut()
            .context("missing native MoE scratch")?
            .depth = Some(DepthWork {
            bank: alloc(device, DType::F32, &[4, 1, K])?,
            stats: alloc(device, DType::F32, &[1, 5, 2])?,
            gate: state::ordered::gate::Work::new(device)?,
        });
        Ok(result)
    }

    pub(super) fn allocate(device: &MlxDevice, rows: usize) -> Result<Self> {
        u32::try_from(rows)?;
        Ok(Self(Some(Native {
            depth: None,
            nv: None,
            mx: None,
            public: None,
            input: alloc(device, DType::BF16, &[rows, K])?,
            status: alloc(device, DType::U32, &[1])?,
        })))
    }

    pub(super) fn packed<'a>(
        &'a mut self,
        o: &Ops<'_>,
        w: &'a Weights,
        input: &MlxBuffer,
        command: &mut mlx_native::CommandEncoder,
    ) -> Result<(&'a MlxBuffer, &'a MlxBuffer)> {
        let n = input.shape()[0];
        if self.0.as_ref().is_none_or(|s| s.input.shape()[0] != n) {
            self.0 = None;
            *self = Self::allocate(o.device, n)?;
        }
        if let Some(layer) = &w.public_expert {
            let s = self.0.as_mut().context("missing native MoE scratch")?;
            s.public(o.device)?;
            s.status.as_mut_slice::<u32>()?[0] = 0;
            let workspace = s.public.as_mut().context("missing public MoE scratch")?;
            workspace.encode(
                command,
                &mut o.registry.borrow_mut(),
                o.device,
                layer,
                1,
                &[1; 4][..n],
                input,
                &s.status,
            )?;
            return Ok((&workspace.accumulated, &s.status));
        }
        let Prepared {
            workspace,
            status,
            layer,
            ..
        } = prepare(self, w, o.device)?;
        workspace.encode(
            command,
            &mut o.registry.borrow_mut(),
            o.device,
            layer,
            1,
            &[1; 4][..n],
            input,
            status,
            false,
        )?;
        Ok((&workspace.accumulated, status))
    }
}

struct Prepared<'s> {
    workspace: &'s mut experts::Workspace,
    input: &'s mut MlxBuffer,
    status: &'s MlxBuffer,
    layer: &'s experts::Layer,
}

fn prepare<'s>(scratch: &'s mut Scratch, w: &'s Weights, d: &MlxDevice) -> Result<Prepared<'s>> {
    let layer = w
        .expert
        .as_ref()
        .context("missing packed Inkling experts")?;
    let scratch = scratch.0.as_mut().context("missing native MoE scratch")?;
    scratch.source(d, layer)?;
    let workspace = if layer.is_nv() {
        &mut scratch.nv
    } else {
        &mut scratch.mx
    }
    .as_mut()
    .context("missing source MoE scratch")?;
    let input = &mut scratch.input;
    scratch.status.as_mut_slice::<u32>()?[0] = 0;
    Ok(Prepared {
        workspace,
        input,
        status: &scratch.status,
        layer,
    })
}

fn pack<'a>(input: &mut MlxBuffer, rows: impl ExactSizeIterator<Item = &'a [f32]>) -> Result<()> {
    ensure!(rows.len() == input.shape()[0], "incorrect routed row count");
    for (dest, x) in input.as_mut_slice::<bf16>()?.chunks_exact_mut(K).zip(rows) {
        ensure!(x.len() == K, "wrong packed expert width");
        for (dst, &v) in dest.iter_mut().zip(x) {
            *dst = bf16::from_f32(v);
        }
    }
    Ok(())
}

// The convolution and commit both round F32 on first read. Transfer the
// producer buffer itself to the slot, leaving its previous raw plane in
// scratch. Both buffers have identical shape and live through completion.
pub(super) fn encode_visit<'a>(
    o: &mut Ops<'_>,
    w: &Weights,
    x: depth::Ffn<'a>,
    raw: &mut MlxBuffer,
    capture_mid: bool,
) -> Result<(mlx_native::CommandEncoder, Option<&'a depth::Gate>)> {
    if let Some(layer) = &w.public_expert {
        let s = o.scratch.0.as_mut().context("missing native MoE scratch")?;
        s.public(o.device)?;
        s.status.as_mut_slice::<u32>()?[0] = 0;
        let workspace = s.public.as_mut().context("missing public MoE scratch")?;
        let (mut command, gate, input) = match x {
            depth::Ffn::Host(values) => {
                ensure!(
                    values.len() == workspace.input.element_count(),
                    "wrong public input extent"
                );
                workspace
                    .input
                    .as_logical_mut_slice::<f32>()?
                    .copy_from_slice(&values);
                (o.device.command_encoder()?, None, workspace.input.clone())
            }
            depth::Ffn::Gated(gate, command) => (command, Some(gate), gate.result.clone()),
        };
        let n = raw.shape()[0] as u32;
        workspace.encode(
            &mut command,
            &mut o.registry.borrow_mut(),
            o.device,
            layer,
            n,
            &[n],
            &input,
            &s.status,
        )?;
        if let Some(g) = gate.filter(|g| g.device_check()) {
            g.encode_check(
                &mut command,
                &mut o.registry.borrow_mut(),
                o.device,
                &s.status,
            )?;
        }
        std::mem::swap(&mut workspace.accumulated, raw);
        return Ok((command, gate));
    }
    let Prepared {
        workspace,
        input,
        status,
        layer,
    } = prepare(&mut o.scratch, w, o.device)?;
    let (mut command, gate, input) = match x {
        depth::Ffn::Host(values) => {
            ensure!(
                values.len() == raw.element_count(),
                "wrong packed input extent"
            );
            pack(input, values.chunks_exact(K))?;
            (o.device.command_encoder()?, None, &*input)
        }
        depth::Ffn::Gated(gate, cmd) => (cmd, Some(gate), &gate.result),
    };
    if let Some(matrix) = w.matrix(profile::DOWN) {
        ensure!(
            gate.is_none() && raw.shape()[0] == 1,
            "C3 W2 requires one serial row"
        );
        let mut r = o.registry.borrow_mut();
        workspace.encode_mx_input(&mut command, &mut r, o.device, layer, input, status)?;
        command.commit_and_wait()?;
        check_status(status, w)?;
        command = matrix.down(o.device, &mut r, workspace, status)?;
    } else {
        workspace.encode(
            &mut command,
            &mut o.registry.borrow_mut(),
            o.device,
            layer,
            raw.shape()[0] as u32,
            &[raw.shape()[0] as u32],
            input,
            status,
            capture_mid,
        )?;
    }
    if let Some(g) = gate.filter(|g| g.device_check()) {
        g.encode_check(&mut command, &mut o.registry.borrow_mut(), o.device, status)?;
    }
    std::mem::swap(&mut workspace.accumulated, raw);
    Ok((command, gate))
}

// One serial workspace per lane. The map belongs to the shared weight bank;
// these mutable planes never cross lane, tile or cohort boundaries.
struct DepthWork {
    bank: MlxBuffer,
    stats: MlxBuffer,
    gate: state::ordered::gate::Work,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_depth(
    scratch: &mut Scratch,
    e: &mut mlx_native::CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    depth: &state::ordered::gate::Controller,
    msg: Option<&[Vec<f32>]>,
    w: &Weights,
    blocks: &[Vec<f32>],
    residual: &MlxBuffer,
    raw: &mut MlxBuffer,
) -> Result<()> {
    let s = scratch.0.as_mut().context("missing native MoE scratch")?;
    if w.public_expert.is_some() {
        s.public(d)?;
    } else {
        s.source(
            d,
            w.expert
                .as_ref()
                .context("missing packed Inkling experts")?,
        )?;
    }
    let work = s.depth.as_mut().context("missing serial depth workspace")?;
    let n = blocks.len();
    ensure!((1..=4).contains(&n), "invalid Inkling depth stack");
    for (dest, src) in work
        .bank
        .as_logical_mut_slice::<f32>()?
        .chunks_exact_mut(K)
        .zip(blocks)
    {
        ensure!(src.len() == K, "invalid depth stream");
        dest.copy_from_slice(src);
    }
    let bank = work.bank.slice_view(0, n * K).with_shape(vec![n, 1, K])?;
    let stats = work
        .stats
        .slice_view(0, 2 * (n + 1))
        .with_shape(vec![1, n + 1, 2])?;
    if let Some(m) = msg {
        work.gate.message(&m[3], normalized_values(&m[3]))?;
        work.gate.encode(
            depth,
            e,
            r,
            d,
            &bank,
            residual,
            w.get("ffn_depth_query")?,
            w.get("ffn_norm.weight")?,
            &stats,
            &s.input,
            w.get("loop_mlp_down.weight")?,
            w.get("loop_mlp_forget.weight")?,
            w.get("loop_mlp_gain.weight")?,
        )?;
    } else {
        depth.depth.dispatch(
            e,
            r,
            d,
            &bank,
            residual,
            w.get("ffn_depth_query")?,
            w.get("ffn_norm.weight")?,
            &stats,
            &s.input,
        )?;
    }
    s.status.as_mut_slice::<u32>()?[0] = 0;
    if let Some(layer) = &w.public_expert {
        let workspace = s.public.as_mut().context("missing public MoE scratch")?;
        workspace.encode(e, r, d, layer, 1, &[1], &s.input, &s.status)?;
        std::mem::swap(&mut workspace.accumulated, raw);
    } else {
        let layer = w
            .expert
            .as_ref()
            .context("missing packed Inkling experts")?;
        let workspace = if layer.is_nv() { &mut s.nv } else { &mut s.mx }
            .as_mut()
            .context("missing source MoE scratch")?;
        workspace.encode(e, r, d, layer, 1, &[1], &s.input, &s.status, false)?;
        std::mem::swap(&mut workspace.accumulated, raw);
    }
    Ok(())
}

pub(super) fn check_depth(scratch: &Scratch, blocks: usize, message: bool) -> Result<()> {
    let s = scratch.0.as_ref().context("missing native MoE scratch")?;
    let work = s.depth.as_ref().context("missing serial depth workspace")?;
    if message {
        work.gate.validate()?;
    }
    // A zero inverse RMS or nonfinite score can be hidden by a finite blend.
    for pair in work.stats.as_logical_slice::<f32>()?[..2 * (blocks + 1)].chunks_exact(2) {
        ensure!(
            pair[0] > 0. && pair[0].is_finite() && pair[1].is_finite(),
            "invalid Inkling depth statistics"
        );
    }
    ensure!(
        s.input
            .as_logical_slice::<bf16>()?
            .iter()
            .all(|x| x.is_finite()),
        "nonfinite Inkling depth output"
    );
    Ok(())
}

pub(super) fn check_status(status: &MlxBuffer, w: &Weights) -> Result<()> {
    let status = status.as_logical_slice::<u32>()?[0];
    ensure!(
        status == 0,
        "Inkling packed expert failure at physical {}: status {status:#x}",
        w.physical()
    );
    Ok(())
}

pub(super) fn check_visit(
    scratch: &Scratch,
    gate: Option<&depth::Gate>,
    w: &Weights,
    trace: &mut Trace,
    raw: &MlxBuffer,
) -> Result<()> {
    let scratch = scratch.0.as_ref().context("missing native MoE scratch")?;
    if let Some(gate) = gate {
        // On failure re-scan in host order before reporting an expert error.
        if !gate.device_check() || scratch.status.as_logical_slice::<u32>()?[0] != 0 {
            gate.check()?;
        }
    }
    check_status(&scratch.status, w)?;
    if trace.enabled() {
        if w.public_expert.is_some() {
            let workspace = scratch
                .public
                .as_ref()
                .context("missing public MoE scratch")?;
            trace.record("moe/router", workspace.logits.as_logical_slice()?);
            let ids = workspace.ids.as_logical_slice::<u32>()?;
            trace.ints(
                "moe/ids",
                &ids.iter().map(|&id| i64::from(id)).collect::<Vec<_>>(),
            );
            trace.record("moe/weights", workspace.weights.as_logical_slice()?);
            trace.record(
                "moe/public/input",
                workspace.trace_input()?.as_logical_slice()?,
            );
            trace.record("moe/public/gate", workspace.gate.as_logical_slice()?);
            trace.record("moe/public/up", workspace.up.as_logical_slice()?);
            trace.record("moe/w2/intermediate", workspace.mid.as_logical_slice()?);
            trace.record("moe/down", workspace.down.as_logical_slice()?);
            trace.record("moe/accumulated", raw.as_logical_slice()?);
            return Ok(());
        }
        let layer = w
            .expert
            .as_ref()
            .context("missing packed Inkling experts")?;
        let workspace = if layer.is_nv() {
            &scratch.nv
        } else {
            &scratch.mx
        }
        .as_ref()
        .context("missing source MoE scratch")?;
        capture(
            trace,
            workspace,
            layer,
            gate.map_or(&scratch.input, |g| &g.result),
            raw,
        )?;
    }
    Ok(())
}

fn capture(
    trace: &mut Trace,
    workspace: &experts::Workspace,
    layer: &experts::Layer,
    input: &MlxBuffer,
    raw: &MlxBuffer,
) -> Result<()> {
    trace.record("moe/router", workspace.logits.as_logical_slice()?);
    let ids = workspace.ids.as_logical_slice::<u32>()?;
    let ids: [i64; S] = std::array::from_fn(|i| i64::from(ids[i]));
    trace.ints("moe/ids", &ids);
    trace.record("moe/weights", workspace.weights.as_logical_slice()?);
    activation(
        trace,
        "moe/w13",
        &floats(input)?,
        K,
        layer.is_nv(),
        Some(&workspace.first),
    )?;
    trace.record("moe/w2/w13", &floats(&workspace.w13)?);
    let mid = floats(&workspace.mid)?;
    trace.record("moe/w2/intermediate", &mid);
    activation(
        trace,
        "moe/w2",
        &mid,
        mid.len() / S,
        layer.is_nv(),
        Some(&workspace.second),
    )?;
    trace.record("moe/down", &floats(&workspace.down)?);
    trace.record("moe/accumulated", raw.as_logical_slice()?);
    Ok(())
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |max, x| max.max(x.abs()))
}

// E4M3FN: subnormals are multiples of 2^-9; normal exponent bias is 7.
fn e4(code: u8) -> f32 {
    let m = code & 127;
    let x = if m < 8 {
        f32::from(m) / 512.0
    } else {
        f32::from_bits((u32::from(m) + (120 << 3)) << 20)
    };
    if code & 128 != 0 {
        -x
    } else {
        x
    }
}

fn round_e4(x: f32) -> u8 {
    let m = x.abs().min(448.0);
    let code = if m < 1.0 / 64.0 {
        (m * 512.0).round_ties_even() as u8
    } else {
        let bits = m.to_bits();
        let rounded = (bits + 0x7ffff + ((bits >> 20) & 1)) >> 20;
        (rounded - (120 << 3)) as u8
    };
    code | (u8::from(x.is_sign_negative()) << 7)
}

fn e2(code: u8) -> f32 {
    let x = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][usize::from(code & 7)];
    if code & 8 != 0 {
        -x
    } else {
        x
    }
}

fn round_e2(x: f32) -> u8 {
    let mut code = 0;
    for midpoint in [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] {
        if x.abs() < midpoint || (x.abs() == midpoint && code % 2 == 0) {
            break;
        }
        code += 1;
    }
    code | (u8::from(x.is_sign_negative()) << 3)
}

struct Trial {
    scale: u8,
    inverse: f32,
    codes: [u8; 8],
    error: f32,
}

fn trial(x: &[f32], scale: u8, decoder: f32, outer: f32) -> Trial {
    let s = e4(scale);
    let inverse = (1.0 / (s * decoder)).min(f32::MAX);
    let mut codes = [0; 8];
    let mut errors = [0.; 16];
    for (i, &v) in x.iter().enumerate() {
        let code = round_e2(v * inverse);
        codes[i / 2] |= code << (4 * (i % 2));
        errors[i] = (e2(code) * s * outer - v).abs();
    }
    // B2 uses an adjacent-pair tree, not a left fold or a wider sum.
    for n in [8, 4, 2, 1] {
        for i in 0..n {
            errors[i] = errors[2 * i] + errors[2 * i + 1];
        }
    }
    Trial {
        scale,
        inverse,
        codes,
        error: errors[0],
    }
}

fn mx_scale(code: u8) -> f32 {
    f32::from_bits(if code == 0 {
        1 << 22
    } else {
        u32::from(code) << 23
    })
}

// The packed API exposes the winning bytes and outer factor, not the two
// trials. Reconstruct the latter from the actual BF16 producer only for
// diagnostics. Cross-check every winner, then decode the *device* planes.
// The reduced control has no native planes and consumes its own winners.
fn activation(
    trace: &mut Trace,
    path: &str,
    rows: &[f32],
    width: usize,
    nv: bool,
    native: Option<&experts::Planes>,
) -> Result<Vec<f32>> {
    let mut codes = Vec::with_capacity(if nv { rows.len() / 2 } else { rows.len() });
    let mut scales = Vec::with_capacity(rows.len() / if nv { 16 } else { 32 });
    let mut outer = Vec::new();
    if nv {
        let mut amax = Vec::new();
        let mut encoder = Vec::new();
        let mut decoder = Vec::new();
        let mut inverse6 = Vec::new();
        let mut inverse4 = Vec::new();
        let mut error6 = Vec::new();
        let mut error4 = Vec::new();
        let mut choose4 = Vec::new();
        for row in rows.chunks_exact(width) {
            let a = peak(row);
            let e = (1536.0 / a).min(f32::MAX);
            let d = 1.0 / e;
            let o = a * (1.0 / 1536.0);
            amax.push(a);
            encoder.push(e);
            decoder.push(d);
            outer.push(o);
            for block in row.chunks_exact(16) {
                let m = peak(block);
                let six = trial(block, round_e4(m * (e * (1.0 / 6.0))), d, o);
                let four = trial(block, round_e4(m * (e * (1.0 / 4.0))), d, o);
                inverse6.push(six.inverse);
                inverse4.push(four.inverse);
                error6.push(six.error);
                error4.push(four.error);
                let use4 = four.error < six.error;
                choose4.push(i64::from(use4));
                let best = if use4 { four } else { six };
                codes.extend_from_slice(&best.codes);
                scales.push(best.scale);
            }
        }
        for (name, field) in [
            ("amax", amax),
            ("encoder", encoder),
            ("decoder", decoder),
            ("inverse6", inverse6),
            ("inverse4", inverse4),
            ("error6", error6),
            ("error4", error4),
        ] {
            trace.record(&format!("{path}/{name}"), &field);
        }
        trace.ints(&format!("{path}/choose4"), &choose4);
    } else {
        for block in rows.chunks_exact(32) {
            let raw = peak(block) * (1.0 / 448.0);
            let exp = if raw <= mx_scale(0) {
                0
            } else {
                ((raw.to_bits() + 0x7fffff) >> 23).min(254) as u8
            };
            scales.push(exp);
            let inverse = 1.0 / mx_scale(exp);
            codes.extend(block.iter().map(|&x| round_e4(x * inverse)));
        }
    }
    let (codes, scales, outer) = if let Some(planes) = native {
        let actual_codes = planes.codes.as_logical_slice::<u8>()?;
        let actual_scales = planes.scales.as_logical_slice::<u8>()?;
        let actual_outer = planes
            .outer
            .as_ref()
            .map(|b| b.as_logical_slice::<f32>())
            .transpose()?
            .unwrap_or_default();
        ensure!(
            actual_codes == codes
                && actual_scales == scales
                && actual_outer
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(outer.iter().map(|x| x.to_bits())),
            "{path}: reconstructed quantizer decision differs from native planes"
        );
        (actual_codes, actual_scales, actual_outer)
    } else {
        (codes.as_slice(), scales.as_slice(), outer.as_slice())
    };
    for (name, bytes) in [("codes", codes), ("scales", scales)] {
        let ints: Vec<_> = bytes.iter().copied().map(i64::from).collect();
        trace.ints(&format!("{path}/{name}"), &ints);
    }
    let mut values = Vec::with_capacity(rows.len());
    if nv {
        trace.record(&format!("{path}/outer"), outer);
        for (i, &pair) in codes.iter().enumerate() {
            let scale = e4(scales[i / 8]);
            let factor = outer[2 * i / width];
            values.push(e2(pair & 15) * scale * factor);
            values.push(e2(pair >> 4) * scale * factor);
        }
    } else {
        values.extend(
            codes
                .iter()
                .enumerate()
                .map(|(i, &code)| e4(code) * mx_scale(scales[i / 32])),
        );
    }
    trace.record(&format!("{path}/values"), &values);
    Ok(values)
}

#[cfg(test)]
pub(super) fn tiny(o: &mut Ops<'_>, w: &Weights, x: &[f32], trace: &mut Trace) -> Result<Vec<f32>> {
    const N: usize = 32;
    const E: usize = 12;
    let logits = o.linear(w.get("ffn_gate_inp.weight")?, x, false)?;
    let bias = w.get("ffn_gate_inp.bias")?.as_logical_slice::<f32>()?;
    ensure!(
        logits.len() == E && bias.len() == E,
        "wrong tiny router geometry"
    );
    let scores: [f32; E] = std::array::from_fn(|i| sigmoid(logits[i]));
    let rank: [f32; E] = std::array::from_fn(|i| scores[i] + bias[i]);
    ensure!(rank.iter().all(|v| v.is_finite()), "invalid tiny route");
    let mut ids: [usize; E] = std::array::from_fn(|i| i);
    ids.sort_by(|&a, &b| rank[b].partial_cmp(&rank[a]).unwrap());
    let selected: [f32; S] = std::array::from_fn(|i| scores[ids[i]]);
    let total = (0..4).map(|i| selected[i] + selected[i + 4]).sum::<f32>() + 1e-20;
    let weights = selected.map(|s| (s / total) * S as f32);
    trace.record("moe/router", &logits);
    let hits: [i64; S] = std::array::from_fn(|i| ids[i] as i64);
    trace.ints("moe/ids", &hits);
    trace.record("moe/weights", &weights);
    let mut order: [usize; S] = std::array::from_fn(|i| i);
    order.sort_unstable_by_key(|&i| ids[i]);

    // Tiny expert weights are already decoded F32. Do not run the BF16
    // weight GEMV or round an activation reconstruction before its dot.
    let project = |key: &str, outputs: usize, inputs: &[f32]| -> Result<Vec<f32>> {
        let matrix = w.get(key)?;
        ensure!(
            matrix.dtype() == DType::F32 && matrix.shape() == [E, outputs, N],
            "invalid {key} fixture"
        );
        let matrix = matrix.as_logical_slice::<f32>()?;
        let mut result = Vec::with_capacity(S * outputs);
        for (slot, &i) in order.iter().enumerate() {
            let offset = ids[i] * outputs * N;
            let start = if inputs.len() == N { 0 } else { slot * N };
            let row = &inputs[start..start + N];
            for weights in matrix[offset..offset + outputs * N].chunks_exact(N) {
                result.push(bf(short_dot(weights, row)));
            }
        }
        Ok(result)
    };
    let nv = w.physical() < 20;
    let first = activation(trace, "moe/w13", x, N, nv, None)?;
    let up = project("tiny.13", 2 * N, &first)?;
    let cap = |x: f32, c: f32| (x / c).tanh() * c;
    let mid: Vec<_> = up
        .chunks_exact(2)
        .map(|pair| bf(cap(pair[0], 4.) * sigmoid(pair[0]) * cap(pair[1], 25.)))
        .collect();
    trace.record("moe/w2/w13", &up);
    trace.record("moe/w2/intermediate", &mid);
    let second = activation(trace, "moe/w2", &mid, N, nv, None)?;
    let down = project("tiny.2", N, &second)?;
    let mut result = vec![0.0; N];
    for (row, i) in down.chunks_exact(N).zip(order) {
        for (sum, &v) in result.iter_mut().zip(row) {
            *sum += v * weights[i];
        }
    }
    trace.record("moe/down", &down);
    trace.record("moe/accumulated", &result);
    result.iter_mut().for_each(|v| *v = bf(*v));
    Ok(result)
}
