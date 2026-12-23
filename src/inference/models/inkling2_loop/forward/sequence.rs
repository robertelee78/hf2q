//! A visit may write behind the lane's undo journal. The lane alone publishes
//! the new cursor, after all visits and the head succeed.
use super::*;

mod history;
pub(super) mod native;
pub(super) mod packed;
#[cfg(test)]
mod tiny;

const WINDOW: usize = 1024;

#[derive(Clone, Copy)]
struct Shape {
    width: usize,
    heads: usize,
    kv: usize,
    dim: usize,
    relative: usize,
}

const H: Shape = Shape {
    width: 2304,
    heads: 24,
    kv: 8,
    dim: 128,
    relative: 16,
};

#[cfg(test)]
const TINY: Shape = Shape {
    width: 32,
    heads: 4,
    kv: 2,
    dim: 8,
    relative: 4,
};

pub(super) struct Slot {
    owner: Visit,
    pub(super) steering: Option<steering::Site>,
    shape: Shape,
    mode: state::Attention,
    cursor: usize,
    keys: MlxBuffer,
    values: MlxBuffer,
    history: [MlxBuffer; 4],
    row: Row,
    pending: Option<(usize, state::Batch)>,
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

#[cfg(test)]
fn project(
    o: &mut Ops<'_>,
    w: &Weights,
    name: &str,
    input: &[f32],
    dest: &mut MlxBuffer,
) -> Result<()> {
    let projection = o.linear(w.get(name)?, input, true)?;
    ensure!(
        projection.len() == dest.element_count(),
        "invalid {name} extent"
    );
    finite(name, &projection)?;
    dest.as_logical_mut_slice::<f32>()?
        .copy_from_slice(&projection);
    Ok(())
}

impl Row {
    fn new(d: &MlxDevice, rows: usize, global: bool, shape: Shape) -> Result<Self> {
        let width = shape.width;
        let Shape {
            heads,
            kv,
            dim,
            relative,
            ..
        } = shape;
        let k = kv * dim;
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
        let mut row = Self::new(d, rows, global, H)?;
        if wide {
            row.query = wide::padded(d, DType::BF16, &[rows, H.heads, H.dim])?;
            row.relative = wide::padded(d, DType::BF16, &[rows, H.heads, H.relative])?;
            row.key = wide::padded(d, DType::BF16, &[rows, H.kv, H.dim])?;
            row.value = wide::padded(d, DType::BF16, &[rows, H.kv, H.dim])?;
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

    fn encode_inputs(
        &mut self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        cmd: &mut mlx_native::CommandEncoder,
        w: &Weights,
        inputs: &[Vec<f32>],
    ) -> Result<(MlxBuffer, Option<MlxBuffer>, Option<MlxBuffer>)> {
        let rows = self.q.shape()[0];
        let pack = |i: usize| upload(d, DType::F32, &[rows, w.width()], &inputs[i]);
        let q = pack(0)?;
        let k = (inputs.len() == 3).then(|| pack(1)).transpose()?;
        let v = (inputs.len() == 3).then(|| pack(2)).transpose()?;
        let streams = [&q, k.as_ref().unwrap_or(&q), v.as_ref().unwrap_or(&q)];
        self.project_inputs(d, r, cmd, w, streams)?;
        Ok((q, k, v))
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

#[test]
fn projection_rejects_bf16_overflow_before_history_publication() {
    for sign in [0u32, 1 << 31] {
        let value = |bits: u32| f32::from_bits(sign | bits);
        let last = value(0x7f7f_7fff);
        let mut raw = [value(0x7f7f_ffff); 131];
        let mut narrow = [bf16::from_bits((sign >> 16) as u16 | 0x7f7f); 131];
        finite("raw", &raw).unwrap();
        assert!(finite_bf16(&narrow));
        for bits in [0x7f80u16, 0x7f81, 0x7fc0, 0x7fff] {
            raw[129] = value(u32::from(bits) << 16);
            raw[130] = value(0x7fff_ffff);
            narrow[130] = bf16::from_bits((sign >> 16) as u16 | bits);
            assert_eq!(
                finite("raw", &raw).unwrap_err().to_string(),
                "nonfinite Inkling raw[129]"
            );
            assert!(!finite_bf16(&narrow));
        }
        assert!(bf(last).is_finite());
        for bits in [0x7f7f_8000, 0x7f80_0000, 0x7f80_0001, 0x7fc0_0000] {
            let x = value(bits);
            assert!(!bf(x).is_finite());
            let err = check_projection("raw", &[last, x, f32::INFINITY]).unwrap_err();
            assert_eq!(err.to_string(), "nonfinite Inkling raw[1]");
        }
    }
}

impl Slot {
    pub(super) fn with_tile<T>(
        &mut self,
        row: &mut Row,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        std::mem::swap(&mut self.row, row);
        let result = run(self);
        std::mem::swap(&mut self.row, row);
        result
    }

    pub(super) fn new(d: &MlxDevice, width: usize, owner: Visit, capacity: usize) -> Result<Self> {
        let global = owner.global;
        let shape = match width {
            n if n == H.width => H,
            #[cfg(test)]
            n if n == TINY.width => TINY,
            _ => anyhow::bail!("invalid Inkling sequence width {width}"),
        };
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
        let Shape { kv, dim, .. } = shape;
        let k = kv * dim;
        let b = |s: &[usize]| alloc(d, DType::BF16, s);
        Ok(Self {
            owner,
            steering: None,
            shape,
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
            row: Row::new(d, 1, global, shape)?,
            pending: None,
        })
    }

    pub(super) fn cursor(&self) -> usize {
        self.cursor
    }

    fn capacity(&self) -> usize {
        self.keys.shape()[1]
    }

    fn kv_taps<'a>(&self, w: &'a Weights) -> Result<[&'a MlxBuffer; 2]> {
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

    fn visit_batch(&self, w: &Weights, live: &[f32]) -> Result<state::Batch> {
        ensure!(self.pending.is_none(), "attention row already pending");
        let rows = self.row.q.shape()[0];
        ensure!(
            w.width() == self.shape.width && live.len() == rows * w.width(),
            "incorrect visit width"
        );
        ensure!(
            matches!(self.mode, state::Attention::Global { .. })
                == crate::arch::entries::inkling2_loop::GLOBAL.contains(&(w.physical() as u32)),
            "incorrect attention mode for physical layer {}",
            w.physical()
        );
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

    fn validate(&self, w: &Weights, inputs: &[Vec<f32>], live: &[f32]) -> Result<state::Batch> {
        let batch = self.visit_batch(w, live)?;
        let rows = self.row.q.shape()[0];
        ensure!(
            inputs.len() == 3
                || (inputs.len() == 1 && matches!(self.mode, state::Attention::Local)),
            "expected shared local input or three separate attention streams"
        );
        for input in inputs {
            ensure!(
                input.len() == rows * w.width(),
                "incorrect attention input width"
            );
            finite("attention input", input)?;
        }
        Ok(batch)
    }

    pub(super) fn attend(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        inputs: depth::Streams<'_>,
        write: &mut native::Writeback,
        trace: &mut Trace,
    ) -> Result<()> {
        let live = write.live.as_logical_slice::<f32>()?;
        let batch = match &inputs {
            depth::Streams::Host(xs) => self.validate(w, xs, live)?,
            depth::Streams::Gated(..) => self.visit_batch(w, live)?,
        };
        self.attention(o, w, batch, trace, inputs, write)?;
        self.residual(w, batch, write.result.as_logical_slice()?, trace)
    }

    fn check_gate(&mut self, trace: &mut Trace) -> Result<()> {
        let row = &mut self.row;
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
            if trace.enabled() {
                trace.record(name, &floats(value)?);
            }
        }
        let gated = row.gated.as_logical_slice::<f32>()?;
        finite("attention/gated", gated)?;
        trace.record("attention/sink", row.sink.as_logical_slice::<f32>()?);
        trace.record("attention/gated", gated);
        Ok(())
    }

    fn residual(
        &mut self,
        w: &Weights,
        batch: state::Batch,
        residual: &[f32],
        trace: &mut Trace,
    ) -> Result<()> {
        finite("residual", residual)?;
        trace.record("residual", residual);
        self.pending = Some((w.physical(), batch));
        Ok(())
    }

    fn pending_batch(&self, w: &Weights, residual: &[f32]) -> Result<state::Batch> {
        let (p, batch) = self.pending.context("no attention row pending")?;
        ensure!(
            w.physical() == p && w.width() == self.shape.width,
            "mismatched pending visit"
        );
        ensure!(
            residual.len() == self.row.q.shape()[0] * w.width(),
            "incorrect FFN width"
        );
        finite("residual", residual)?;
        Ok(batch)
    }

    pub(super) fn experts(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        write: &mut native::Writeback,
        x: depth::Ffn<'_>,
        trace: &mut Trace,
    ) -> Result<()> {
        let residual = write.live.as_logical_slice::<f32>()?;
        #[cfg(test)]
        if self.shape.width == TINY.width {
            let depth::Ffn::Host(values) = x else {
                anyhow::bail!("tiny fixture has no message controller")
            };
            let out = moe::tiny(o, w, &values, trace)?;
            let batch = self.stage_output(w, residual, &out)?;
            self.writer(o, w, batch, write, true, trace, None)?;
            return self.finish_output(write.result.as_logical_slice()?, false, trace);
        }
        let batch = self.pending_batch(w, residual)?;
        let (command, gate) = moe::encode_visit(o, w, x, &mut self.row.raw[3], trace.enabled())?;
        self.writer(o, w, batch, write, true, trace, Some(command))?;
        moe::check_visit(&o.scratch, gate, w, trace, &self.row.raw[3])?;
        self.finish_planes(&mut write.result, &write.live, false, trace)
    }

    fn finish_planes(
        &mut self,
        result: &mut MlxBuffer,
        residual: &MlxBuffer,
        checked: bool,
        trace: &mut Trace,
    ) -> Result<()> {
        if let Some(site) = &self.steering {
            site.apply(
                result.as_logical_mut_slice()?,
                residual.as_logical_slice()?,
                trace,
            )?;
        }
        // The device checked the output, but not what steering wrote after it.
        let checked = checked && self.steering.is_none();
        self.finish_output(result.as_logical_slice()?, checked, trace)
    }

    #[cfg(test)]
    fn stage_output(&mut self, w: &Weights, residual: &[f32], out: &[f32]) -> Result<state::Batch> {
        let batch = self.pending_batch(w, residual)?;
        ensure!(out.len() == w.width(), "incorrect FFN width");
        ensure!(
            out.iter().all(|&x| x.is_finite() && bf(x) == x),
            "expected finite BF16 MoE output"
        );
        self.row.raw[3]
            .as_logical_mut_slice::<f32>()?
            .copy_from_slice(out);
        Ok(batch)
    }

    fn finish_output(&mut self, result: &[f32], checked: bool, trace: &mut Trace) -> Result<()> {
        if !checked {
            finite("output", result)?;
        }
        #[cfg(test)]
        if self.shape.width == TINY.width {
            self.tiny_commit()?;
        }
        self.pending = None;
        let next = self.cursor + 1;
        trace.record("output", result);
        if trace.enabled() {
            trace.ints("cursor", &[next as i64]);
            trace.ints("offset", &[next.saturating_sub(self.capacity()) as i64]);
            for (i, history) in self.history.iter().enumerate() {
                let width = history.shape()[2];
                let rings = history.as_logical_slice::<bf16>()?;
                let mut chronological = Vec::with_capacity(next.min(4) * width);
                for pos in next.saturating_sub(4)..next {
                    let start = pos % 4 * width;
                    chronological.extend(rings[start..start + width].iter().map(|x| x.to_f32()));
                }
                finite("committed history", &chronological)?;
                trace.record(&format!("history/{i}"), &chronological);
            }
        }
        Ok(())
    }

    // N3 fuses bias and probability into gated PV. Reconstruct these two
    // diagnostic fields only from its actual query, relative, key and sink
    // producers. The native graph never consumes this reconstruction. The
    // reduced-width test control also uses this routine to form its own PV.
    fn probabilities(&self, w: &Weights, trace: &mut Trace) -> Result<Vec<f32>> {
        let Shape {
            heads,
            kv,
            dim,
            relative,
            ..
        } = self.shape;
        let q = self.row.query.as_logical_slice::<bf16>()?;
        let rel = self.row.relative.as_logical_slice::<bf16>()?;
        let key = self.row.key.as_logical_slice::<bf16>()?;
        let prior = self.keys.as_logical_slice::<bf16>()?;
        let sink = self.row.sink.as_logical_slice::<f32>()?;
        let table = w.get("attn_rel_logits.weight")?;
        ensure!(
            table.shape() == [relative, WINDOW] && table.dtype() == DType::BF16,
            "invalid relative profile table"
        );
        let table = table.as_logical_slice::<bf16>()?;
        let n = (self.cursor + 1).min(self.capacity());
        let scale = (dim as f32).sqrt().recip();
        let mut bias = Vec::with_capacity(heads * n);
        let mut probability = Vec::with_capacity(heads * n);
        for h in 0..heads {
            let group = h / (heads / kv);
            let mut peak = sink[h];
            for age in (0..n).rev() {
                let b = if age < WINDOW {
                    bf((0..relative)
                        .map(|r| rel[h * relative + r].to_f32() * table[r * WINDOW + age].to_f32())
                        .sum())
                } else {
                    0.0
                };
                bias.push(b);
                let k = if age == 0 {
                    key
                } else {
                    &prior[(self.cursor - age) % self.capacity() * kv * dim..]
                };
                let dot = bf((0..dim)
                    .map(|i| q[h * dim + i].to_f32() * k[group * dim + i].to_f32())
                    .sum());
                let score = bf(bf(dot * scale) + b);
                peak = peak.max(score);
                probability.push(score);
            }
            let scores = &mut probability[h * n..];
            let mut denom = 0.0;
            for score in &mut *scores {
                *score = (*score - peak).exp();
                denom += *score;
            }
            // Sink is the last logit, with no corresponding value vector.
            let inv = (denom + (sink[h] - peak).exp()).recip();
            for score in scores {
                *score = bf(*score * inv);
            }
        }
        finite("attention/bias", &bias)?;
        finite("attention/probability", &probability)?;
        trace.record("attention/bias", &bias);
        trace.record("attention/probability", &probability);
        Ok(probability)
    }
}

#[cfg(test)]
impl Slot {
    /// I3 replay reads the just-published physical row, independently of the
    /// prefix snapshot layout used for export. Never return a staged write.
    pub(super) fn published_kv(&self, owner: Visit, next: usize) -> Result<[&[u16]; 2]> {
        ensure!(next > 0 && self.matches(owner, next), "unpublished KV row");
        let width = self.shape.kv * self.shape.dim;
        let start = (next - 1) % self.capacity() * width;
        let k = &self.keys.as_logical_slice::<u16>()?[start..start + width];
        let v = &self.values.as_logical_slice::<u16>()?[start..start + width];
        ensure!(
            k == self.row.key.as_logical_slice::<u16>()?
                && v == self.row.value.as_logical_slice::<u16>()?,
            "KV commit mismatch for {owner:?} at {next}"
        );
        Ok([k, v])
    }

    /// Import the three preceding B2 input rows, not any graph outputs.
    pub(super) fn seed(&mut self, kv: &[f32], histories: [&[f32]; 4]) -> Result<()> {
        ensure!(
            self.cursor == 0 && self.pending.is_none() && self.capacity() >= 3,
            "invalid prefix state"
        );
        let k = self.shape.kv * self.shape.dim;
        ensure!(kv.len() == 3 * 2 * k, "invalid prefix KV extent");
        for (history, input) in self.history.iter().zip(histories) {
            ensure!(
                input.len() == 3 * history.shape()[2],
                "invalid prefix history extent"
            );
        }
        ensure!(
            kv.iter()
                .chain(histories.into_iter().flatten())
                .all(|&x| x.is_finite() && bf(x) == x),
            "expected finite BF16 prefix"
        );
        for (stream, plane) in [&mut self.keys, &mut self.values].into_iter().enumerate() {
            let dst = plane.as_logical_mut_slice::<bf16>()?;
            for (row, pair) in dst.chunks_exact_mut(k).zip(kv.chunks_exact(2 * k)) {
                for (y, &x) in row.iter_mut().zip(&pair[stream * k..]) {
                    *y = bf16::from_f32(x);
                }
            }
        }
        for (history, input) in self.history.iter_mut().zip(histories) {
            for (dst, &x) in history
                .as_logical_mut_slice::<bf16>()?
                .iter_mut()
                .zip(input)
            {
                *dst = bf16::from_f32(x);
            }
        }
        self.cursor = 3;
        Ok(())
    }
}
