//! Per-physical-layer packed MoE, candidate arithmetic only. The bundle loader
//! owns provenance, placement admission and full payload validation. Different
//! visits may share these immutable banks, never concurrent writable scratch.
use anyhow::{ensure, Context, Result};
use mlx_native::ops::{inkling_activation as aq, inkling_expert as op};
use mlx_native::{CommandEncoder, DType, GgmlType, GgufFile, KernelRegistry, MlxBuffer, MlxDevice};

pub mod public;

pub const CONTROL: &str = "inkling2-a566b244-pdecode-t-eager-cpu-v1";
pub(super) const K: usize = 2304;
const H: usize = 1152;
const E: usize = 128;
pub(super) const S: usize = 8;
const IDS: [u32; E] = {
    let mut ids = [0; E];
    let mut i = 0;
    while i < E {
        ids[i] = i as u32;
        i += 1;
    }
    ids
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Nv,
    Mx,
}

impl Format {
    fn layer(index: usize) -> Result<Self> {
        ensure!(
            index < 24,
            "expected physical expert layer, not visit index"
        );
        Ok(if index < 20 { Self::Nv } else { Self::Mx })
    }
    fn packed_row(self, width: usize) -> usize {
        match self {
            Self::Nv => width / 64 * 36,
            Self::Mx => width / 32 * 33,
        }
    }
    fn activation(self, width: usize) -> (usize, usize) {
        match self {
            Self::Nv => (width / 2, width / 16),
            Self::Mx => (width, width / 32),
        }
    }
    fn factor(self) -> usize {
        if self == Self::Nv {
            4
        } else {
            0
        }
    }
}

fn alloc(d: &MlxDevice, t: DType, shape: &[usize]) -> Result<MlxBuffer> {
    Ok(d.alloc_buffer(
        shape.iter().product::<usize>() * t.size_of(),
        t,
        shape.to_vec(),
    )?)
}

fn tensor<'a>(
    file: &'a GgufFile,
    name: &str,
    ty: GgmlType,
    shape: &[usize],
) -> Result<mlx_native::gguf::GgufTensorSource<'a>> {
    let src = file.tensor_source(name)?;
    let info = src.tensor_info();
    ensure!(
        info.shape == shape && info.ggml_type == ty,
        "{name}: wrong Inkling expert type or geometry"
    );
    Ok(src)
}

// Two 64-row NV or 32-row MX strips. Both divide a half of the gate
// plane, so the panel stream splits exactly at the Metal buffer boundary.
pub(super) const PANEL_STAGING: usize = 2 * 64 * (K / 64 * 36);
const _: () = assert!(2 * 32 * (K / 32 * 33) <= PANEL_STAGING);

fn panel_bytes(format: Format, out: &mut [u8], a: &[u8], b: &[u8], c: &[u8], d: &[u8]) {
    if format == Format::Nv {
        transpose(out, a, b, c, d);
        return;
    }
    // Keep the 32 code quads contiguous; the final quad holds their exponents.
    for (i, block) in out.chunks_exact_mut(4 * 33).enumerate() {
        let at = i * 33;
        let codes = at + 1..at + 33;
        transpose(
            &mut block[..128],
            &a[codes.clone()],
            &b[codes.clone()],
            &c[codes.clone()],
            &d[codes],
        );
        block[128..].copy_from_slice(&[a[at], b[at], c[at], d[at]]);
    }
}

fn transpose(out: &mut [u8], a: &[u8], b: &[u8], c: &[u8], d: &[u8]) {
    for ((((dest, &a), &b), &c), &d) in out.chunks_exact_mut(4).zip(a).zip(b).zip(c).zip(d) {
        dest.copy_from_slice(&[a, b, c, d]);
    }
}

fn load_panels(
    format: Format,
    w13: &mlx_native::gguf::GgufTensorSource<'_>,
    w2: &mlx_native::gguf::GgufTensorSource<'_>,
    first: &mut [u8],
    second: &mut [u8],
    down: Option<&mut [u8]>,
) -> Result<()> {
    let row = format.packed_row(K);
    let strip = match format {
        Format::Nv => 64,
        Format::Mx => 32,
    };
    let staging = 2 * strip * row;
    let plane = H * row;
    let mut buf = vec![0u8; staging];
    let mut start = w13.range().start;
    for (lo, hi) in first
        .chunks_exact_mut(plane)
        .zip(second.chunks_exact_mut(plane))
    {
        let (g, u) = buf.split_at_mut(strip * row);
        let mut offset = start;
        for dst in lo
            .chunks_exact_mut(staging)
            .chain(hi.chunks_exact_mut(staging))
        {
            w13.read_exact_at(offset, g)?;
            w13.read_exact_at(offset + plane as u64, u)?;
            for ((out, gate), up) in dst
                .chunks_exact_mut(4 * row)
                .zip(g.chunks_exact(2 * row))
                .zip(u.chunks_exact(2 * row))
            {
                panel_bytes(
                    format,
                    out,
                    &gate[..row],
                    &up[..row],
                    &gate[row..],
                    &up[row..],
                );
            }
            offset += g.len() as u64;
        }
        start += 2 * plane as u64;
    }
    let Some(down) = down else {
        return Ok(());
    };
    let r = format.packed_row(H);
    let mut offset = w2.range().start;
    for dst in down.chunks_mut(staging) {
        let src = &mut buf[..dst.len()];
        w2.read_exact_at(offset, src)?;
        for (out, rows) in dst.chunks_exact_mut(4 * r).zip(src.chunks_exact(4 * r)) {
            panel_bytes(
                format,
                out,
                &rows[..r],
                &rows[r..2 * r],
                &rows[2 * r..3 * r],
                &rows[3 * r..],
            );
        }
        offset += dst.len() as u64;
    }
    Ok(())
}

struct Bank {
    weights: MlxBuffer,
    factors: Option<MlxBuffer>,
}

impl Bank {
    fn arg(&self) -> op::Packed<'_> {
        match &self.factors {
            Some(factors) => op::Packed::Nvfp4 {
                weights: &self.weights,
                factors,
            },
            None => op::Packed::Mxfp8(&self.weights),
        }
    }
}

pub struct Layer {
    format: Format,
    router: MlxBuffer,
    bias: MlxBuffer,
    gate_up: Bank,
    up: MlxBuffer,
    down: Option<Bank>,
    #[cfg(test)]
    hit_ids: Option<[u32; S]>,
}

impl Layer {
    fn expert_ids(&self) -> &[u32] {
        #[cfg(test)]
        if let Some(ids) = &self.hit_ids {
            return ids;
        }
        &IDS
    }

    pub(super) fn is_nv(&self) -> bool {
        self.format == Format::Nv
    }

    /// Unique payload bytes. Does not include the artifact or allocator overhead.
    pub fn bytes(physical: usize) -> Result<usize> {
        let f = Format::layer(physical)?;
        Ok(E * (K * 2 + 4 + K * (f.packed_row(K) + f.packed_row(H)) + 2 * f.factor()))
    }

    /// Caller supplies the remaining per-layer resident payload allowance.
    /// Keep the original packed codes and scales. Never expand the weight bank.
    pub fn load(d: &MlxDevice, file: &GgufFile, physical: usize, allowance: usize) -> Result<Self> {
        ensure!(
            Self::bytes(physical)? <= allowance,
            "Inkling expert bank exceeds admission"
        );
        Self::place(d, file, physical, false)
    }

    pub(super) fn place(
        d: &MlxDevice,
        file: &GgufFile,
        physical: usize,
        replace_down: bool,
    ) -> Result<Self> {
        let format = Format::layer(physical)?;
        ensure!(
            !replace_down || format == Format::Mx,
            "C3 only replaces MX W2"
        );
        let base = format!("blk.{physical}.ffn_");
        let ty = if format == Format::Nv {
            GgmlType::NVFP4
        } else {
            GgmlType::MXFP8
        };
        let router_src = tensor(
            file,
            &format!("{base}gate_inp.weight"),
            GgmlType::BF16,
            &[E, K],
        )?;
        let bias_src = tensor(file, &format!("{base}gate_inp.bias"), GgmlType::F32, &[E])?;
        let matrix = |name: &str, width| -> Result<_> {
            let prefix = format!("{base}{name}_exps");
            let name = format!("{prefix}.weight");
            let src = tensor(file, &name, ty, &[E, K, width])?;
            // Verify the marker, amax, divisor and exact companion equality before placement.
            let rows = file.inkling_expert_rows(&name)?;
            ensure!(
                rows.row_bytes() == format.packed_row(width),
                "wrong packed expert row size"
            );
            let scale = if format == Format::Nv {
                Some(tensor(
                    file,
                    &format!("{prefix}.scale"),
                    GgmlType::F32,
                    &[E],
                )?)
            } else {
                None
            };
            Ok((src, scale))
        };
        let (w13, s13) = matrix("gate_up", K)?;
        let (w2, s2) = matrix("down", H)?;
        let mut router = alloc(d, DType::BF16, &[E, K])?;
        router_src.read_exact_at(
            router_src.range().start,
            bytemuck::cast_slice_mut(router.as_mut_slice::<u16>()?),
        )?;
        let load_f32 = |src: mlx_native::gguf::GgufTensorSource<'_>| -> Result<_> {
            let mut x = alloc(d, DType::F32, &[E])?;
            src.read_exact_at(
                src.range().start,
                bytemuck::cast_slice_mut(x.as_mut_slice::<f32>()?),
            )?;
            Ok(x)
        };
        let bias = load_f32(bias_src)?;
        let row = format.packed_row(K);
        let matrix = |rows: usize, bytes| alloc(d, DType::U8, &[E, rows / 4, bytes, 4]);
        let mut gate = matrix(H, row)?;
        let mut up = matrix(H, row)?;
        let mut down = (!replace_down)
            .then(|| matrix(K, format.packed_row(H)))
            .transpose()?;
        let first = gate.as_mut_slice::<u8>()?;
        let second = up.as_mut_slice::<u8>()?;
        load_panels(
            format,
            &w13,
            &w2,
            first,
            second,
            down.as_mut().map(|x| x.as_mut_slice::<u8>()).transpose()?,
        )?;
        Ok(Self {
            format,
            router,
            bias,
            gate_up: Bank {
                weights: gate,
                factors: s13.map(load_f32).transpose()?,
            },
            up,
            down: down
                .map(|weights| -> Result<_> {
                    Ok(Bank {
                        weights,
                        factors: s2.map(load_f32).transpose()?,
                    })
                })
                .transpose()?,
            #[cfg(test)]
            hit_ids: None,
        })
    }
}

pub(super) struct Planes {
    pub(super) codes: MlxBuffer,
    pub(super) scales: MlxBuffer,
    pub(super) outer: Option<MlxBuffer>,
}
impl Planes {
    fn new(d: &MlxDevice, f: Format, rows: usize, width: usize) -> Result<Self> {
        let (c, s) = f.activation(width);
        Ok(Self {
            codes: alloc(d, DType::U8, &[rows, c])?,
            scales: alloc(d, DType::U8, &[rows, s])?,
            outer: (f == Format::Nv)
                .then(|| alloc(d, DType::F32, &[rows]))
                .transpose()?,
        })
    }
    fn destination(&self) -> aq::Planes<'_> {
        aq::Planes {
            codes: &self.codes,
            scales: &self.scales,
            outer: self.outer.as_ref(),
        }
    }
    fn source(&self) -> op::Activation<'_> {
        op::Activation {
            codes: &self.codes,
            scales: &self.scales,
            outer: self.outer.as_ref(),
        }
    }
}

// Reuse the map and one decoded activation plane across both projections.
// No expanded weight bank or per-expert activation padding.
struct Grouped {
    map: MlxBuffer,
    pairs: MlxBuffer,
}

pub(super) fn grouped_words(rows: usize) -> Option<[usize; 2]> {
    (5..=128)
        .contains(&rows)
        .then_some([op::GroupedScratch::MAP_WORDS, rows * S * H])
}

fn group_shape(stride: u32, valid: &[u32]) -> Option<[usize; 2]> {
    if valid.iter().any(|&v| v != stride) {
        return None;
    }
    grouped_words(stride as usize * valid.len())
}

fn reconstruction(format: Format, rows: usize) -> Option<[usize; 2]> {
    (format == Format::Nv && rows == 1).then_some([S, H])
}

pub struct Workspace {
    grouped: Option<Grouped>,
    reconstructed: Option<MlxBuffer>,
    format: Format,
    rows: usize,
    pub(super) logits: MlxBuffer,
    pub(super) ids: MlxBuffer,
    pub(super) weights: MlxBuffer,
    pub(super) first: Planes,
    pub(super) second: Planes,
    pub(super) w13: MlxBuffer,
    pub(super) mid: MlxBuffer,
    pub(super) down: MlxBuffer,
    pub(super) accumulated: MlxBuffer,
    output: MlxBuffer,
}

impl Workspace {
    /// Exact scratch payload for the lane-major shape, excluding the caller's
    /// input and shared sticky status. Reusable for any layer in the same format.
    pub fn bytes(physical: usize, stride: u32, valid: &[u32]) -> Result<usize> {
        op::Batch::new(stride, valid)?;
        let f = Format::layer(physical)?;
        let activation = |k| {
            let (c, s) = f.activation(k);
            c + s + f.factor()
        };
        let rows = stride as usize * valid.len();
        let grouped = group_shape(stride, valid).map_or(0, |[map, pairs]| 4 * (map + pairs));
        let direct = reconstruction(f, rows).map_or(0, |[s, k]| 4 * s * k);
        Ok(grouped
            + direct
            + rows
                * (4 * E + 8 * S + activation(K) + S * activation(H) + 2 * S * (2 * K + H) + 6 * K))
    }
    pub fn new(
        d: &MlxDevice,
        physical: usize,
        stride: u32,
        valid: &[u32],
        allowance: usize,
    ) -> Result<Self> {
        ensure!(
            Self::bytes(physical, stride, valid)? <= allowance,
            "Inkling expert workspace exceeds admission"
        );
        let format = Format::layer(physical)?;
        let rows = stride as usize * valid.len();
        let grouped = match group_shape(stride, valid) {
            Some([words, _]) => Some(Grouped {
                map: alloc(d, DType::U32, &[words])?,
                pairs: alloc(d, DType::F32, &[rows * S, H])?,
            }),
            None => None,
        };
        Ok(Self {
            grouped,
            reconstructed: reconstruction(format, rows)
                .map(|shape| alloc(d, DType::F32, &shape))
                .transpose()?,
            format,
            rows,
            logits: alloc(d, DType::F32, &[rows, E])?,
            ids: alloc(d, DType::U32, &[rows, S])?,
            weights: alloc(d, DType::F32, &[rows, S])?,
            first: Planes::new(d, format, rows, K)?,
            second: Planes::new(d, format, rows * S, H)?,
            w13: alloc(d, DType::BF16, &[rows * S, K])?,
            mid: alloc(d, DType::BF16, &[rows * S, H])?,
            down: alloc(d, DType::BF16, &[rows * S, K])?,
            accumulated: alloc(d, DType::F32, &[rows, K])?,
            output: alloc(d, DType::BF16, &[rows, K])?,
        })
    }

    /// Encode without host reads. Order the input before this call. The caller
    /// owns an initially zero U32[1] status and retains buffers until completion;
    /// discard the submission on encode error and the result on any status bit.
    /// Request `capture_mid` only when reading back the BF16 SwiGLU plane.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        layer: &Layer,
        stride: u32,
        valid: &[u32],
        input: &MlxBuffer,
        status: &MlxBuffer,
        capture_mid: bool,
    ) -> Result<&MlxBuffer> {
        let b = op::Batch::new(stride, valid)?;
        let down = layer
            .down
            .as_ref()
            .context("C3 expert requires overlay W2")?;
        self.encode_steps(
            e,
            r,
            d,
            layer,
            stride,
            valid,
            input,
            status,
            Some(down),
            capture_mid,
        )?;
        self.reduce(e, r, d, b, status)?;
        Ok(&self.output)
    }

    pub(super) fn encode_mx_input(
        &mut self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        layer: &Layer,
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        ensure!(
            layer.down.is_none() && !layer.is_nv(),
            "expected C3 MX expert"
        );
        self.encode_steps(e, r, d, layer, 1, &[1], input, status, None, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_steps(
        &mut self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        layer: &Layer,
        stride: u32,
        valid: &[u32],
        input: &MlxBuffer,
        status: &MlxBuffer,
        down: Option<&Bank>,
        capture_mid: bool,
    ) -> Result<()> {
        let b = op::Batch::new(stride, valid)?;
        let q = aq::Batch::new(stride, valid)?;
        ensure!(
            self.format == layer.format && self.rows == stride as usize * valid.len(),
            "expert workspace mismatch"
        );
        let up = match &layer.gate_up.factors {
            Some(factors) => op::Packed::Nvfp4 {
                weights: &layer.up,
                factors,
            },
            None => op::Packed::Mxfp8(&layer.up),
        };
        let mut first = self.first.destination();
        let mut source = self.first.source();
        let mut second = self.second.destination();
        let mut slotted = self.second.source();
        if let Some(values) = self
            .reconstructed
            .as_ref()
            .filter(|_| !capture_mid && layer.gate_up.weights.shape().len() == 4)
        {
            // Both projections consume the quantizer's selected reconstruction.
            // W13 finishes before reduction writes accumulated; W2 needs all eight slots.
            first.codes = &self.accumulated;
            source.codes = &self.accumulated;
            second.codes = values;
            slotted.codes = values;
        }
        b.dispatch_router(e, r, d, input, &layer.router, &self.logits, status)?;
        b.dispatch_top8_and_pack(
            e,
            r,
            d,
            &self.logits,
            &layer.bias,
            &self.ids,
            &self.weights,
            input,
            first,
            status,
        )?;
        // The same workspace may be reused with new valid prefixes. Never
        // expose poisoned padding to an unmasked gather.
        let project = |e: &mut CommandEncoder,
                       r: &mut KernelRegistry,
                       projection: op::Projection<'_>,
                       activation: op::Activation<'_>,
                       out: &MlxBuffer| {
            if let Some(g) = self
                .grouped
                .as_ref()
                .filter(|_| valid.iter().all(|&v| v == stride))
            {
                b.dispatch_grouped_project(
                    e,
                    r,
                    d,
                    projection,
                    layer.expert_ids(),
                    &self.ids,
                    activation,
                    out,
                    status,
                    op::GroupedScratch {
                        map: &g.map,
                        pairs: Some(&g.pairs),
                    },
                )
            } else {
                b.dispatch_ordered_project(
                    e,
                    r,
                    d,
                    projection,
                    layer.expert_ids(),
                    op::Routing::Top8(&self.ids),
                    activation,
                    out,
                    status,
                )
            }
        };
        // The packed control orders both projections identically across
        // row counts. A different W13 reduction can change the W2 codes.
        project(
            e,
            r,
            op::Projection::W13Split {
                gate: layer.gate_up.arg(),
                up,
            },
            source,
            &self.w13,
        )?;
        if layer.is_nv() && !capture_mid {
            q.dispatch_swiglu_nvfp4(e, r, d, &self.w13, second, status)?;
        } else {
            b.dispatch_swiglu(e, r, d, &self.w13, &self.mid, status)?;
            q.dispatch(e, r, d, &self.mid, self.second.destination(), status)?;
        }
        if let Some(down) = down {
            project(e, r, op::Projection::W2(down.arg()), slotted, &self.down)?;
        }
        Ok(())
    }

    pub(super) fn reduce(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        b: op::Batch,
        status: &MlxBuffer,
    ) -> Result<()> {
        b.dispatch_reduce(
            e,
            r,
            d,
            &self.ids,
            &self.weights,
            &self.down,
            &self.accumulated,
            &self.output,
            status,
        )?;
        Ok(())
    }
}

// Calibration replays W13 from the already packed first row, with explicit
// expert IDs. Do not dispatch W2, reduction or a model-state writer here.
#[cfg(test)]
impl Workspace {
    pub(super) fn pilot(
        &mut self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        layer: &Layer,
        status: &MlxBuffer,
        base: usize,
    ) -> Result<()> {
        ensure!(
            self.format == Format::Mx && layer.format == Format::Mx && self.rows == 1,
            "C3 pilot requires a single MX row"
        );
        for (i, id) in self
            .ids
            .as_logical_mut_slice::<u32>()?
            .iter_mut()
            .enumerate()
        {
            *id = (base + i) as u32;
        }
        let mut e = d.command_encoder()?;
        let batch = op::Batch::new(1, &[1])?;
        batch.dispatch_ordered_project(
            &mut e,
            r,
            d,
            op::Projection::W13Split {
                gate: layer.gate_up.arg(),
                up: op::Packed::Mxfp8(&layer.up),
            },
            layer.expert_ids(),
            op::Routing::Top8(&self.ids),
            self.first.source(),
            &self.w13,
            status,
        )?;
        batch.dispatch_swiglu(&mut e, r, d, &self.w13, &self.mid, status)?;
        aq::Batch::new(1, &[1])?.dispatch(
            &mut e,
            r,
            d,
            &self.mid,
            self.second.destination(),
            status,
        )?;
        e.commit_and_wait()?;
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod fixture;

#[cfg(test)]
mod tests;
