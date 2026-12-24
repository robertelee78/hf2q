//! A visit may write behind the lane's undo journal. The lane alone publishes
//! the new cursor, after all visits and the head succeed.
use super::*;

mod history;
pub(super) mod native;

const WINDOW: usize = 1024;

const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const DIM: usize = 128;
const KV: usize = KV_HEADS * DIM;
const RELATIVE: usize = 16;

pub(super) struct Slot {
    owner: Visit,
    pub(super) steering: Option<steering::Site>,
    mode: state::Attention,
    cursor: usize,
    pub(super) keys: MlxBuffer,
    pub(super) values: MlxBuffer,
    pub(super) history: [MlxBuffer; 4],
    pending: Option<(usize, state::Batch)>,
}

/// One visit of a prompt tile: the conversation's cache and the tile's rows.
pub(super) struct Half<'t> {
    pub(super) slot: &'t mut Slot,
    pub(super) row: &'t mut Row,
}

impl std::ops::Deref for Half<'_> {
    type Target = Slot;
    fn deref(&self) -> &Slot {
        self.slot
    }
}
impl std::ops::DerefMut for Half<'_> {
    fn deref_mut(&mut self) -> &mut Slot {
        self.slot
    }
}

// Reuse the projected and normalized row buffers, including across ring wrap.
// Only key, value and the four *raw* streams participate in commit.
pub(super) struct Row {
    q: MlxBuffer,
    rel: MlxBuffer,
    sink: MlxBuffer,
    gate: MlxBuffer,
    dynamic: Option<[MlxBuffer; 2]>,
    raw: [MlxBuffer; 4],
    query: MlxBuffer,
    relative: MlxBuffer,
    key: MlxBuffer,
    value: MlxBuffer,
    gated: MlxBuffer,
    scratch: Option<MlxBuffer>,
    // Use the tensor attention, whose planes are padded to whole blocks.
    wide: bool,
}

// Scan finite tiles as an integer maximum so the CPU can check whole vectors.
// Only failed tiles need a second pass to identify the first bad element.
fn check_magnitude(site: &str, values: &[f32], limit: u32) -> Result<()> {
    let magnitude = |x: &f32| x.to_bits() & 0x7fff_ffff;
    if values.iter().map(magnitude).fold(0, u32::max) >= limit {
        let i = values.iter().position(|x| magnitude(x) >= limit).unwrap();
        anyhow::bail!("nonfinite Inkling {site}[{i}]");
    }
    Ok(())
}

pub(super) fn finite(site: &str, values: &[f32]) -> Result<()> {
    check_magnitude(site, values, 0x7f80_0000)
}

pub(super) fn finite_bf16(values: &[bf16]) -> bool {
    values
        .iter()
        .map(|v| v.to_bits() & 0x7fff)
        .fold(0, u16::max)
        < 0x7f80
}

impl Row {
    fn new(d: &MlxDevice, rows: usize, global: bool) -> Result<Self> {
        let (heads, kv, dim, relative, k) = (HEADS, KV_HEADS, DIM, RELATIVE, KV);
        let width = WIDTH;
        let f = |s: &[usize]| alloc(d, DType::F32, s);
        let b = |s: &[usize]| alloc(d, DType::BF16, s);
        Ok(Self {
            q: f(&[rows, heads, dim])?,
            rel: f(&[rows, heads, relative])?,
            sink: f(&[rows, heads])?,
            gate: f(&[rows, heads, dim])?,
            dynamic: if global {
                Some([f(&[rows, kv, 4])?, f(&[rows, kv, 4])?])
            } else {
                None
            },
            raw: [
                f(&[rows, k])?,
                f(&[rows, k])?,
                f(&[rows, width])?,
                f(&[rows, width])?,
            ],
            query: b(&[rows, heads, dim])?,
            relative: b(&[rows, heads, relative])?,
            key: b(&[rows, kv, dim])?,
            value: b(&[rows, kv, dim])?,
            gated: f(&[rows, heads, dim])?,
            scratch: None,
            wide: false,
        })
    }

    pub(super) fn history_at(&self, index: usize, mut dest: &mut [u16]) -> Result<()> {
        for raw in &self.raw {
            let width = raw.shape()[1];
            let values = &raw.as_logical_slice::<f32>()?[index * width..(index + 1) * width];
            let (row, rest) = dest.split_at_mut(width);
            for (dst, &src) in row.iter_mut().zip(values) {
                *dst = bf16::from_f32(src).to_bits();
            }
            dest = rest;
        }
        Ok(())
    }

    pub(super) fn tile(d: &MlxDevice, rows: usize, global: bool, wide: bool) -> Result<Self> {
        let mut row = Self::new(d, rows, global)?;
        if wide {
            row.query = wide::padded(d, DType::BF16, &[rows, HEADS, DIM])?;
            row.relative = wide::padded(d, DType::BF16, &[rows, HEADS, RELATIVE])?;
            row.key = wide::padded(d, DType::BF16, &[rows, KV_HEADS, DIM])?;
            row.value = wide::padded(d, DType::BF16, &[rows, KV_HEADS, DIM])?;
            row.wide = true;
        }
        Ok(row)
    }

    // The local, non-messaged path broadcasts one input. Global and
    // messaged visits each have three independent normalized streams.
    fn projections(
        &mut self,
        mut f: impl FnMut(&'static str, usize, &mut MlxBuffer) -> Result<()>,
    ) -> Result<()> {
        f("attn_q.weight", 0, &mut self.q)?;
        f("attn_rel.weight", 0, &mut self.rel)?;
        f("attn_k.weight", 1, &mut self.raw[0])?;
        f("attn_v.weight", 2, &mut self.raw[1])?;
        if let Some([dk, dv]) = &mut self.dynamic {
            f("attn_k_sconv.weight_proj", 1, dk)?;
            f("attn_v_sconv.weight_proj", 2, dv)?;
        }
        f("attn_sink.weight", 0, &mut self.sink)?;
        f("attn_gate.weight", 0, &mut self.gate)
    }

    fn check_projections(&self) -> Result<()> {
        let planes = [&self.q, &self.rel, &self.sink, &self.gate];
        let rest = self.dynamic.iter().flatten().chain(&self.raw[..3]);
        for plane in planes.into_iter().chain(rest) {
            check_projection("attention projection", plane.as_logical_slice()?)?;
        }
        Ok(())
    }

    fn project_inputs(
        &mut self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        cmd: &mut mlx_native::CommandEncoder,
        w: &Weights,
        streams: [&MlxBuffer; 3],
    ) -> Result<()> {
        let rows = self.q.shape()[0];
        let widening = self.gated.slice_view(0, self.gated.element_count());
        self.projections(|name, i, dst| {
            let flat = dst.with_shape(vec![rows, dst.element_count() / rows])?;
            w.project_input(cmd, r, d, name, streams[i], &flat, &widening)
        })
    }
}

// The exact midpoint between max finite BF16 and overflow ties to infinity.
// Compare unsigned magnitudes so infinities and every NaN fail as well.
fn check_projection(name: &str, values: &[f32]) -> Result<()> {
    check_magnitude(name, values, 0x7f7f_8000)
}

/// Room for a whole context takes memory only as it is written. The rows after
/// the end of a history are unspecified: see `Slot::pad`.
fn plane(d: &MlxDevice, global: bool, shape: &[usize]) -> Result<MlxBuffer> {
    if !global {
        return alloc(d, DType::BF16, shape);
    }
    let bytes = shape.iter().product::<usize>() * DType::BF16.size_of();
    // SAFETY: every read stays below the end of the history, except the last
    // block of the wide attention, which `pad` writes before each tile.
    Ok(unsafe { d.alloc_buffer_for_overwrite(bytes, DType::BF16, shape.to_vec())? })
}

impl Slot {
    pub(super) fn new(d: &MlxDevice, width: usize, owner: Visit, capacity: usize) -> Result<Self> {
        let global = owner.global;
        ensure!(width == WIDTH, "invalid Inkling sequence width {width}");
        ensure!(
            (1..=1 << 20).contains(&capacity),
            "invalid Inkling context capacity"
        );
        let mode = if global {
            state::Attention::Global {
                capacity: capacity as u32,
            }
        } else {
            state::Attention::Local
        };
        let slots = if global { capacity } else { WINDOW };
        let (kv, dim, k) = (KV_HEADS, DIM, KV);
        let b = |s: &[usize]| alloc(d, DType::BF16, s);
        Ok(Self {
            owner,
            steering: None,
            mode,
            cursor: 0,
            keys: plane(d, global, &[1, slots, kv, dim])?,
            values: plane(d, global, &[1, slots, kv, dim])?,
            history: [
                b(&[1, 4, k])?,
                b(&[1, 4, k])?,
                b(&[1, 4, width])?,
                b(&[1, 4, width])?,
            ],
            pending: None,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.keys.shape()[1]
    }

    pub(super) fn kv_taps<'a>(&self, w: &'a Weights) -> Result<[&'a MlxBuffer; 2]> {
        Ok(match self.mode {
            state::Attention::Global { .. } => [
                w.get("attn_k_sconv.static_w")?,
                w.get("attn_v_sconv.static_w")?,
            ],
            state::Attention::Local => [
                w.taps("attn_k_sconv.weight")?,
                w.taps("attn_v_sconv.weight")?,
            ],
        })
    }
}

impl Half<'_> {
    fn visit_batch(&self, live: &[f32]) -> Result<state::Batch> {
        ensure!(self.pending.is_none(), "attention row already pending");
        let rows = self.row.q.shape()[0];
        ensure!(live.len() == rows * WIDTH, "incorrect visit width");
        // A wide tile starts from the previous visit's checked output.
        if !self.row.wide {
            finite("live", live)?;
        }
        let lane = state::Lane {
            start: self.cursor as u32,
            valid: rows as u32,
        };
        Ok(if self.row.wide {
            state::Batch::new(self.mode, lane.valid, &[lane])?
        } else {
            state::Batch::serial_tile(self.mode, lane)?
        })
    }

    pub(super) fn attend(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        gates: &[depth::Gate],
        mut e: mlx_native::CommandEncoder,
        write: &mut native::Writeback,
    ) -> Result<()> {
        let batch = self.visit_batch(write.live.as_logical_slice()?)?;
        self.encode_gated(o, w, gates, &mut e, batch)?;
        self.encode_attention_output(batch, o, w, &mut e, gates)?;
        self.encode_writer(o, w, batch, write, false, &mut e)?;
        e.commit_and_wait()?;
        self.check_attention_output(o, gates)?;
        self.residual(w, batch, write.result.as_logical_slice()?)
    }

    fn check_gate(&self) -> Result<()> {
        let row = &self.row;
        for (name, value) in [
            ("attention/query", &row.query),
            ("attention/key", &row.key),
            ("attention/value", &row.value),
            ("attention/rel", &row.relative),
        ] {
            ensure!(
                finite_bf16(value.as_logical_slice::<bf16>()?),
                "nonfinite {name}"
            );
        }
        finite("attention/gated", row.gated.as_logical_slice()?)
    }

    fn residual(&mut self, w: &Weights, batch: state::Batch, residual: &[f32]) -> Result<()> {
        finite("residual", residual)?;
        self.pending = Some((w.physical(), batch));
        Ok(())
    }

    pub(super) fn experts(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        gate: &depth::Gate,
        mut e: mlx_native::CommandEncoder,
        write: &mut native::Writeback,
    ) -> Result<()> {
        let (physical, batch) = self.pending.context("no attention row pending")?;
        ensure!(w.physical() == physical, "mismatched pending visit");
        finite("residual", write.live.as_logical_slice()?)?;
        moe::encode_tile(o, w, gate, &mut e, &mut self.row.raw[3])?;
        self.encode_writer(o, w, batch, write, true, &mut e)?;
        e.commit_and_wait()?;
        moe::check_tile(&o.scratch, gate, w)?;
        self.finish_planes(&mut write.result, &write.live, false)
    }

    fn finish_planes(
        &mut self,
        result: &mut MlxBuffer,
        residual: &MlxBuffer,
        checked: bool,
    ) -> Result<()> {
        if let Some(site) = &self.steering {
            site.apply(result.as_logical_mut_slice()?, residual.as_logical_slice()?)?;
        }
        // The device checked the output, but not what steering wrote after it.
        if !checked || self.steering.is_some() {
            finite("output", result.as_logical_slice()?)?;
        }
        self.pending = None;
        Ok(())
    }
}
