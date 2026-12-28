//! A visit may write behind the lane's undo journal. The lane alone publishes
//! the new cursor, after all visits and the head succeed.
use super::*;

mod history;
pub(super) mod native;

/// Keys and values that a local visit keeps.
pub(super) const WINDOW: usize = 1024;

const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const DIM: usize = 128;
const KV: usize = KV_HEADS * DIM;
const RELATIVE: usize = 16;
const OUTPUT: &str = "attn_output.weight";
/// Width of one place of such a ring: a key and a value.
pub(super) const RING: usize = 2 * KV;

pub(super) struct Slot {
    owner: Visit,
    pub(super) steering: Option<Rc<steering::Site>>,
    mode: state::Attention,
    cursor: usize,
    pub(super) keys: MlxBuffer,
    pub(super) values: MlxBuffer,
    pub(super) history: [MlxBuffer; 4],
    pending: Option<(usize, Option<state::Batch>)>,
}

/// One visit of a prompt tile: the conversation's cache and the tile's rows.
pub(super) struct Half<'t> {
    pub(super) slot: &'t mut Slot,
    pub(super) row: &'t mut Row,
    /// The visit's place in the caches, and the positions that the tile keeps
    /// on its way.
    pub(super) borders: (usize, &'t [cache::recovery::Border]),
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
    // Also the projections for tiles.
    tiles: bool,
    // All projections of this visit have a kernel for tiles. The planes of the
    // projections, of the gated output and of its projection hold BF16 then,
    // and the kernels that write them test the values.
    narrow: bool,
    // First rows of this visit whose attention and experts nobody reads.
    // Their planes keep finite values of an earlier visit.
    skip: usize,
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
            tiles: false,
            narrow: false,
            skip: 0,
        })
    }

    /// Raw key, value and both writers as this visit stored them.
    fn raw(&self) -> Result<[MlxBuffer; 4]> {
        let mut raw = self.raw.clone();
        if self.narrow {
            for plane in &mut raw[..3] {
                *plane = planes::narrow(plane)?;
            }
        }
        Ok(raw)
    }

    pub(super) fn history_at(&self, index: usize, mut dest: &mut [u16]) -> Result<()> {
        for raw in self.raw()? {
            let width = raw.shape()[1];
            let at = index * width..(index + 1) * width;
            let (row, rest) = dest.split_at_mut(width);
            if raw.dtype() == DType::BF16 {
                row.copy_from_slice(&raw.as_logical_slice::<u16>()?[at]);
            } else {
                for (dst, &src) in row.iter_mut().zip(&raw.as_logical_slice::<f32>()?[at]) {
                    *dst = bf16::from_f32(src).to_bits();
                }
            }
            dest = rest;
        }
        Ok(())
    }

    /// Key and value of one row, as the ring holds them.
    pub(super) fn ring_at(&self, index: usize, dest: &mut [u16]) -> Result<()> {
        let planes = [&self.key, &self.value];
        for (plane, part) in planes.into_iter().zip(dest.chunks_exact_mut(KV)) {
            part.copy_from_slice(&plane.as_logical_slice::<u16>()?[index * KV..(index + 1) * KV]);
        }
        Ok(())
    }

    pub(super) fn tile(d: &MlxDevice, rows: usize, global: bool, reading: Reading) -> Result<Self> {
        let mut row = Self::new(d, rows, global)?;
        if reading != Reading::Narrow {
            row.query = wide::padded(d, DType::BF16, &[rows, HEADS, DIM])?;
            row.relative = wide::padded(d, DType::BF16, &[rows, HEADS, RELATIVE])?;
            row.key = wide::padded(d, DType::BF16, &[rows, KV_HEADS, DIM])?;
            row.value = wide::padded(d, DType::BF16, &[rows, KV_HEADS, DIM])?;
            row.gated = wide::padded(d, DType::F32, &[rows, HEADS, DIM])?;
            row.wide = true;
            row.tiles = reading == Reading::Tiles;
        }
        Ok(row)
    }

    /// Say whether a visit has to give all rows or only the end of the tile:
    /// the scores need its last row, the short histories the last four, and
    /// their journal the one before those. At least 64 rows are left: for few
    /// rows the experts have other kernels, which round differently.
    pub(super) fn only_end(&mut self, end: bool) {
        let rows = self.q.shape()[0];
        let skip = rows.saturating_sub(experts::BLOCK) / experts::BLOCK * experts::BLOCK;
        self.skip = if end && self.tiles { skip } else { 0 };
    }

    /// Every plane that has a row for each row of a tile.
    pub(super) fn planes(&mut self) -> impl Iterator<Item = experts::Plane<'_>> {
        let one = [&mut self.q, &mut self.rel, &mut self.sink, &mut self.gate];
        let one = one.into_iter().chain(self.dynamic.iter_mut().flatten());
        let blocks = [
            &mut self.query,
            &mut self.relative,
            &mut self.key,
            &mut self.value,
            &mut self.gated,
        ];
        let one = one.chain(&mut self.raw).map(|plane| (plane, false));
        one.chain(blocks.map(|plane| (plane, true)))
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

    // A single shared scan pays for the dispatch only on longer prompts.
    fn device_check(&self) -> bool {
        self.q.shape()[0] >= 28
    }

    fn project_inputs(
        &mut self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        cmd: &mut mlx_native::CommandEncoder,
        w: &Weights,
        streams: [&MlxBuffer; 3],
        status: &MlxBuffer,
    ) -> Result<()> {
        let rows = self.q.shape()[0];
        let widening = self.gated.slice_view(0, self.gated.element_count());
        let (wide, tiles) = (self.wide, self.tiles);
        let mut narrow = tiles && self.device_check() && w.has_tile(OUTPUT);
        self.projections(|name, _, _| {
            narrow &= w.has_tile(name);
            Ok(())
        })?;
        if std::mem::replace(&mut self.narrow, narrow) != narrow {
            // The output projection reads all rows, and those left out would
            // hold values of the other type.
            self.skip = 0;
        }
        self.projections(|name, i, dst| {
            let mut flat = dst.with_shape(vec![rows, dst.element_count() / rows])?;
            if narrow {
                flat = planes::narrow(&flat)?;
            }
            if tiles && w.project_tile(cmd, r, d, name, streams[i], &flat, status)? {
                return Ok(());
            }
            w.project_input(cmd, r, d, name, streams[i], &flat, &widening)
        })?;
        if wide {
            cmd.memory_barrier();
        }
        Ok(())
    }
}

// The exact midpoint between max finite BF16 and overflow ties to infinity.
// Compare unsigned magnitudes so infinities and every NaN fail as well.
fn check_projection(name: &str, values: &[f32]) -> Result<()> {
    check_magnitude(name, values, 0x7f7f_8000)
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
            keys: b(&[1, slots, kv, dim])?,
            values: b(&[1, slots, kv, dim])?,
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
    /// The most rows of a `state::Batch`.
    pub(super) const BATCH: usize = 4096;

    /// None for a tile with more rows than such a batch may have. Only the
    /// kernels for BF16 planes read those.
    fn visit_batch(&self, live: &MlxBuffer) -> Result<Option<state::Batch>> {
        ensure!(self.pending.is_none(), "attention row already pending");
        let rows = self.row.q.shape()[0];
        ensure!(
            live.element_count() == rows * WIDTH,
            "incorrect visit width"
        );
        // A wide tile starts from the previous visit's checked output, which
        // the GPU may still be writing.
        if !self.row.wide {
            finite("live", live.as_logical_slice()?)?;
        }
        let lane = state::Lane {
            start: self.cursor as u32,
            valid: rows as u32,
        };
        if self.row.wide && rows > Self::BATCH {
            return Ok(None);
        }
        Ok(Some(if self.row.wide {
            state::Batch::new(self.mode, lane.valid, &[lane])?
        } else {
            state::Batch::serial_tile(self.mode, lane)?
        }))
    }

    pub(super) fn attend(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        gates: &[depth::Gate],
        mut e: mlx_native::CommandEncoder,
        write: &mut native::Writeback,
    ) -> Result<()> {
        let batch = self.visit_batch(&write.live)?;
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

    fn residual(
        &mut self,
        w: &Weights,
        batch: Option<state::Batch>,
        residual: &[f32],
    ) -> Result<()> {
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
        finish: impl FnOnce(&Ops<'_>, &mut mlx_native::CommandEncoder, &native::Writeback),
    ) -> Result<()> {
        let (physical, batch) = self.pending.context("no attention row pending")?;
        ensure!(w.physical() == physical, "mismatched pending visit");
        finite("residual", write.live.as_logical_slice()?)?;
        let skip = self.row.skip;
        moe::encode_tile(o, w, gate, &mut e, &mut self.row.raw[3], skip)?;
        self.encode_writer(o, w, batch, write, true, &mut e)?;
        finish(o, &mut e, write);
        e.commit_and_wait()?;
        moe::check_tile(&o.scratch, gate, w)?;
        self.finish_planes(&write.result, false)
    }

    fn finish_planes(&mut self, result: &MlxBuffer, checked: bool) -> Result<()> {
        if !checked {
            finite("output", result.as_logical_slice()?)?;
        }
        self.pending = None;
        Ok(())
    }
}
