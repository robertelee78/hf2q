//! Bound a submission window by both the cooperative budget and VISITS.
//! Each submitted visit needs distinct intermediates until the fence, not a
//! persistent set for each logical visit. Cache writes use the row journal.
use super::*;
use depth::{DOWN, FORGET_GAIN, QKV_NORMS};
use mlx_native::CommandEncoder;
use state::ordered::gate::{Controller, Messages};

pub(in super::super::super) const VISITS: usize = 12;
// Depth mixes (QKV, four messages, FFN), four gates (pair, bottleneck,
// forget and gain), residual, boundary save and live.
const DATA: usize = (3 + 4 + 1) * WIDTH + 4 * (4 * WIDTH + 64) + 3 * WIDTH;
// At most five depth sources per query. Statistics occupy their own suffix
// so padding from a previous visit never participates in validation.
pub(in super::super::super) const FLOATS: usize = DATA + (3 + 4 + 1) * 5 * 2;
pub(in super::super::super) const HALVES: usize = 4 * WIDTH;

pub(in super::super::super) struct Pool {
    full: MlxBuffer,
    half: MlxBuffer,
    status: MlxBuffer,
    used: usize,
    narrow: usize,
    scores: usize,
}
impl Pool {
    fn new(d: &MlxDevice) -> Result<Self> {
        Ok(Self {
            full: alloc(d, DType::F32, &[FLOATS])?,
            half: alloc(d, DType::BF16, &[HALVES])?,
            status: alloc(d, DType::U32, &[1])?,
            used: 0,
            narrow: 0,
            scores: 0,
        })
    }
    fn reset(&mut self) -> Result<()> {
        self.used = 0;
        self.narrow = 0;
        self.scores = 0;
        self.status.as_mut_slice::<u32>()?[0] = 0;
        Ok(())
    }
    fn plane(&mut self, m: usize, n: usize) -> Result<MlxBuffer> {
        let start = self.used;
        self.used += m * n;
        ensure!(self.used <= DATA, "visit scratch exhausted");
        Ok(self
            .full
            .slice_view((4 * start) as u64, m * n)
            .with_shape(vec![m, n])?)
    }
    fn stats(&mut self, m: usize, n: usize) -> Result<MlxBuffer> {
        let start = DATA + self.scores;
        self.scores += m * n;
        ensure!(DATA + self.scores <= FLOATS, "visit stats exhausted");
        Ok(self
            .full
            .slice_view((4 * start) as u64, m * n)
            .with_shape(vec![m, n])?)
    }
    fn bf(&mut self) -> Result<MlxBuffer> {
        let start = self.narrow;
        self.narrow += WIDTH;
        ensure!(self.narrow <= HALVES, "visit BF16 scratch exhausted");
        Ok(self
            .half
            .slice_view((2 * start) as u64, WIDTH)
            .with_shape(vec![1, WIDTH])?)
    }
    fn v(&mut self) -> Result<MlxBuffer> {
        self.plane(1, WIDTH)
    }
    fn validate(&self, complete: bool) -> Result<()> {
        let values = self.full.as_logical_slice::<f32>()?;
        let stats = &values[DATA..DATA + self.scores];
        ensure!(
            stats
                .chunks_exact(2)
                .all(|p| p[0] > 0. && p[0].is_finite() && p[1].is_finite()),
            "invalid Inkling depth statistics"
        );
        ensure!(
            finite_bf16(&self.half.as_logical_slice::<bf16>()?[..self.narrow]),
            "nonfinite Inkling depth output or attention row"
        );
        if !complete {
            return finite("attention intermediate", &values[..self.used]);
        }
        // The final allocation is the FFN writer's output.
        let (work, output) = values[..self.used].split_at(self.used - WIDTH);
        finite("chain intermediate", work)?;
        finite("output", output)
    }
}

fn planes(out: &MlxBuffer) -> Result<Vec<MlxBuffer>> {
    (0..out.shape()[0])
        .map(|j| {
            Ok(out
                .slice_view((j * WIDTH * 4) as u64, WIDTH)
                .with_shape(vec![1, WIDTH])?)
        })
        .collect()
}

struct Flow<'a> {
    d: &'a MlxDevice,
    ctl: &'a Controller,
    r: &'a mut KernelRegistry,
    pool: &'a mut Pool,
}
impl Flow<'_> {
    fn mix(
        &mut self,
        e: &mut CommandEncoder,
        x: &[&MlxBuffer],
        q: &MlxBuffer,
    ) -> Result<Vec<MlxBuffer>> {
        let n = q.element_count() / WIDTH;
        let st = self.pool.stats(n, 2 * x.len())?;
        let out = self.pool.plane(n, WIDTH)?;
        self.ctl.chain_mix(e, self.r, self.d, x, q, &st, &out)?;
        planes(&out)
    }
    fn norm(
        &mut self,
        e: &mut CommandEncoder,
        w: &Weights,
        x: &MlxBuffer,
        gamma: &str,
        msg: Option<&[MlxBuffer]>,
        j: usize,
    ) -> Result<MlxBuffer> {
        let y = self.pool.bf()?;
        if let Some(m) = msg {
            let pair = self.pool.plane(1, WIDTH * 2)?;
            let mid = self.pool.plane(1, 64)?;
            let forget = self.pool.v()?;
            let gain = self.pool.v()?;
            self.ctl.tile(
                e,
                self.r,
                self.d,
                x,
                &m[j],
                &pair,
                &mid,
                &forget,
                &gain,
                w.get(gamma)?,
                w.get(DOWN[j])?,
                w.get(FORGET_GAIN[2 * j])?,
                w.get(FORGET_GAIN[2 * j + 1])?,
                &y,
            )?;
        } else {
            self.ctl
                .chain_norm(e, self.r, self.d, x, w.get(gamma)?, &y)?;
        }
        Ok(y)
    }
}
impl Slot {
    fn packed_inputs(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut CommandEncoder,
        w: &Weights,
        xs: &[MlxBuffer],
    ) -> Result<()> {
        let q = &xs[0];
        let k = xs.get(1).unwrap_or(q);
        let v = xs.get(2).unwrap_or(q);
        let row = &self.row;
        if !w.matrices.is_empty() {
            for (name, input, output) in [
                ("attn_q.weight", q, &row.q),
                ("attn_gate.weight", q, &row.gate),
                ("attn_rel.weight", q, &row.rel),
                ("attn_k.weight", k, &row.raw[0]),
                ("attn_v.weight", v, &row.raw[1]),
                ("attn_sink.weight", q, &row.sink),
            ] {
                w.project_input(e, r, d, name, input, output, &row.gated)?;
            }
            if let Some([dk, dv]) = &row.dynamic {
                w.project_input(e, r, d, "attn_k_sconv.weight_proj", k, dk, &row.gated)?;
                w.project_input(e, r, d, "attn_v_sconv.weight_proj", v, dv, &row.gated)?;
            }
            return Ok(());
        }
        let [query, gate] = w.attention_inputs()?;
        let rel = (q, w.get("attn_rel.weight")?, &row.rel);
        let mut group = [rel; 6];
        group[1] = (k, w.get("attn_k.weight")?, &row.raw[0]);
        group[2] = (v, w.get("attn_v.weight")?, &row.raw[1]);
        group[3] = (q, w.get("attn_sink.weight")?, &row.sink);
        let dense = if let Some([dk, dv]) = &row.dynamic {
            group[4] = (k, w.get("attn_k_sconv.weight_proj")?, dk);
            group[5] = (v, w.get("attn_v_sconv.weight_proj")?, dv);
            &group[..]
        } else {
            &group[..4]
        };
        state::PackedInput::dispatch_group(
            e,
            r,
            d,
            q,
            [(query, &row.q), (gate, &row.gate)],
            dense,
        )?;

        Ok(())
    }
}
// Launch a short prefix while encoding the remainder of the same window.
// The queue orders all dependencies. Drain the prefix even on a later
// encode error: abort must not restore cache bytes under an active writer.
#[derive(Default)]
struct Prefix(Option<CommandEncoder>);

impl Prefix {
    fn drain(&mut self) -> Result<()> {
        if let Some(e) = self.0.take() {
            e.wait_until_completed()?;
            e.accumulate_gpu_busy();
        }
        Ok(())
    }
}

impl Drop for Prefix {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

struct Rows {
    live: MlxBuffer,
    blocks: Vec<MlxBuffer>,
    prev: Option<Vec<MlxBuffer>>,
}

struct Window {
    command: CommandEncoder,
    base: usize,
    n: usize,
    rows: Rows,
    taps: Vec<MlxBuffer>,
    paused: Option<(state::Batch, MlxBuffer, Option<Vec<MlxBuffer>>)>,
    #[cfg(test)]
    captures: Option<Vec<public_proof::DeviceVisit>>,
}

// A prepared command belongs to one pending row. It has not been submitted
// or received its input values. The next resume owns both decisions.
pub(in super::super::super) struct Prepared {
    window: Window,
    input: MlxBuffer,
    cursor: usize,
    start: usize,
    blocks: usize,
    previous: Option<usize>,
}

// A prepared command is indivisible. Keep at least half a solo decode
// quantum (10 ms; measured 12-visit windows were under 4.3 ms on Max).
fn room(until: Instant) -> bool {
    until.saturating_duration_since(Instant::now()) >= std::time::Duration::from_millis(10)
}

impl Prepared {
    fn encode_after(
        t: &mut Target<'_>,
        start: usize,
        current: &Rows,
        base: usize,
        until: Instant,
    ) -> Result<Option<Box<Self>>> {
        // Slot-local projection buffers must be disjoint. The MoE encoder
        // swaps raw[3] handles but never writes their contents from the CPU.
        let plan = VisitPlan::reference().0;
        debug_assert!(plan[start..start + VISITS]
            .iter()
            .all(|next| plan[start - VISITS..start]
                .iter()
                .all(|current| current.cache_slot != next.cache_slot)));
        let blocks = current.blocks.len();
        let previous = current.prev.as_ref().map(Vec::len);
        let input = alloc(
            t.ops.device,
            DType::F32,
            &[1 + blocks + previous.unwrap_or(0), WIDTH],
        )?;
        let mut views = planes(&input)?.into_iter();
        let rows = Rows {
            live: views.next().unwrap(),
            blocks: views.by_ref().take(blocks).collect(),
            prev: previous.map(|_| views.collect()),
        };
        let window = encode(
            t,
            start,
            true,
            VISITS,
            Some(until),
            rows,
            Some(VISITS - base),
        )?;
        if window.n != VISITS || Instant::now() >= until {
            return Ok(None);
        }
        Ok(Some(Box::new(Self {
            window,
            input,
            cursor: t.cursor,
            start,
            blocks,
            previous,
        })))
    }

    fn bind(
        mut self: Box<Self>,
        t: &Target<'_>,
        p: &Pending,
        until: Instant,
    ) -> Result<Option<Window>> {
        if self.cursor != t.cursor
            || self.start != p.logical
            || self.blocks != p.blocks.len()
            || self.previous != p.bank.as_ref().map(Vec::len)
        {
            return Ok(None);
        }
        for &v in &VisitPlan::reference().0[self.start..self.start + VISITS] {
            let slot = &t.slots[v.cache_slot as usize];
            if !slot.matches(v, t.cursor) {
                return Ok(None);
            }
        }
        // No submission is live here. Populate only from the predecessor's
        // checked CPU readback, never from views into a reusable pool.
        let inputs = std::iter::once(&p.live)
            .chain(&p.blocks)
            .chain(p.bank.iter().flatten());
        for (dst, src) in self
            .input
            .as_mut_slice::<f32>()?
            .chunks_exact_mut(WIDTH)
            .zip(inputs)
        {
            dst.copy_from_slice(src);
        }
        Ok(room(until).then_some(self.window))
    }
}

fn encode(
    t: &mut Target<'_>,
    start: usize,
    emit: bool,
    count: usize,
    until: Option<Instant>,
    rows: Rows,
    ahead: Option<usize>,
) -> Result<Window> {
    let Rows {
        mut live,
        mut blocks,
        mut prev,
    } = rows;
    let base = ahead.unwrap_or(0);
    let d = t.ops.device;
    let mut r = t.ops.registry.borrow_mut();
    let ctl = t.bank.depth.as_ref().context("missing chain controller")?;
    let mut n = 0;
    let mut taps = Vec::new();
    let mut e = d.command_encoder()?;
    while t.ops.chain.len() < base + count {
        t.ops.chain.push(Pool::new(d)?);
    }
    let pools = &mut t.ops.chain[base..base + count];
    let plan = VisitPlan::reference().0;
    let mut prefix = Prefix::default();
    let mut paused = None;
    #[cfg(test)]
    let mut captures = t.public_capture.as_ref().map(|_| Vec::new());
    let mut messages = Vec::new().into_iter();
    for pool in pools.iter_mut() {
        pool.reset()?;
    }
    for (logical, v) in plan.iter().copied().enumerate().skip(start).take(count) {
        if n > 0 && until.is_some_and(|deadline| Instant::now() >= deadline) {
            break;
        }
        // Overlap the first visit with encoding the rest. Keep a two-visit
        // window intact rather than paying for two single-visit submissions.
        if ahead.is_none() && n == 1 && count > 2 {
            let tail = d.command_encoder()?;
            e.commit();
            prefix.0 = Some(std::mem::replace(&mut e, tail));
        }
        let encoded = (|| -> Result<()> {
            let w = &t.bank.layers[v.physical as usize];
            let slot = &mut t.slots[v.cache_slot as usize];
            ensure!(
                slot.matches(v, t.cursor) && w.physical() == v.physical as usize,
                "slot mismatch"
            );
            if v.physical == 6 && v.pass > 1 {
                prev = Some(restart(&mut blocks, &mut live)?);
            }
            #[cfg(test)]
            let captured = captures.as_ref().map(|_| {
                public_proof::DeviceVisit::input(
                    logical,
                    v,
                    &live,
                    &blocks,
                    if v.pass > 1 { prev.as_deref() } else { None },
                )
            });
            // A restart freezes the two sources for the entire pass. Only
            // prepare this window's mixes; a deadline can still discard any
            // unused scratch without writing a future visit's KV or history.
            if v.pass > 1 && messages.len() == 0 {
                let pair = prev.as_ref().context("missing prior")?;
                let visits = plan[logical..start + count]
                    .iter()
                    .take_while(|next| next.pass == v.pass);
                let mut jobs = Vec::with_capacity(count - n);
                for (next, pool) in visits.zip(&mut pools[n..]) {
                    jobs.push(Messages {
                        query: t.bank.layers[next.physical as usize].get("message_query")?,
                        stats: pool.stats(4, 4)?,
                        output: pool.plane(4, WIDTH)?,
                    });
                }
                ctl.chain_messages(&mut e, &mut r, d, [&pair[0], &pair[1]], &jobs)?;
                messages = jobs.into_iter();
            }
            let mut pipe = Flow {
                d,
                r: &mut r,
                ctl,
                pool: &mut pools[n],
            };
            if emit && TAPS.contains(&(logical as u32)) {
                taps.push(live.with_shape(vec![1, WIDTH])?);
            }
            let xs = if v.physical == 0 {
                vec![live.with_shape(vec![1, WIDTH])?]
            } else {
                let x: Vec<_> = blocks.iter().chain([&live]).collect();
                pipe.mix(&mut e, &x, w.get("attn_depth_query")?)?
            };
            let msg = messages.next().map(|job| planes(&job.output)).transpose()?;
            let streams = if v.global || msg.is_some() { 3 } else { 1 };
            let mut inputs = Vec::with_capacity(streams);
            if let Some(m) = msg.as_ref() {
                let mut paths = Vec::with_capacity(3);
                for j in 0..3 {
                    paths.push(state::ordered::gate::Path {
                        x: &xs[if v.global { j } else { 0 }],
                        msg: &m[j],
                        gamma: w.get(if v.global {
                            QKV_NORMS[j]
                        } else {
                            "attn_norm.weight"
                        })?,
                        down: w.get(DOWN[j])?,
                        forget_w: w.get(FORGET_GAIN[2 * j])?,
                        gain_w: w.get(FORGET_GAIN[2 * j + 1])?,
                        pair: pipe.pool.plane(1, WIDTH * 2)?,
                        mid: pipe.pool.plane(1, 64)?,
                        forget: pipe.pool.v()?,
                        gain: pipe.pool.v()?,
                        output: pipe.pool.bf()?,
                    });
                }
                ctl.paths(&mut e, pipe.r, d, &paths)?;
                inputs.extend(paths.into_iter().map(|p| p.output));
            } else {
                for j in 0..streams {
                    inputs.push(pipe.norm(
                        &mut e,
                        w,
                        &xs[if v.global { j } else { 0 }],
                        if v.global {
                            QKV_NORMS[j]
                        } else {
                            "attn_norm.weight"
                        },
                        None,
                        j,
                    )?);
                }
            }
            let batch = state::Batch::new(
                slot.mode,
                1,
                &[state::Lane {
                    start: t.cursor as u32,
                    valid: 1,
                }],
            )?;
            if let Some(wide) = t.ops.overlay_inputs.as_deref() {
                // The ordinary GGML projections take F32. Local visits can
                // broadcast one widened row; global and message paths need three.
                // All readers fence their outputs before the next visit reuses it.
                for (input, dst) in inputs.iter().zip(wide) {
                    mlx_native::ops::elementwise::dispatch_cast_bf16_to_f32_with_encoder(
                        &mut e,
                        pipe.r,
                        d.metal_device(),
                        input,
                        dst,
                        WIDTH as u32,
                    )?;
                }
                e.memory_barrier();
                let rows = if streams == 1 {
                    [&wide[0]; 3]
                } else {
                    wide.each_ref()
                };
                slot.row.project_inputs(d, pipe.r, &mut e, w, rows)?;
            } else {
                slot.packed_inputs(d, pipe.r, &mut e, w, &inputs)?;
            }
            slot.encode_attention(d, pipe.r, &mut e, w, batch)?;
            slot.project_output(d, pipe.r, &mut e, w)?;
            let residual = pipe.pool.v()?;
            let save = if v.physical % 6 == 0 {
                Some(pipe.pool.v()?)
            } else {
                None
            };
            let finish = if let Some(s) = &save {
                state::Finish::Boundary { save: s }
            } else {
                state::Finish::Attention
            };
            batch.dispatch_writer(
                &mut e,
                pipe.r,
                d,
                &slot.cache(),
                &slot.row.raw[2],
                w.taps("attn_sconv.weight")?,
                &live,
                finish,
                &residual,
            )?;
            if let Some(b) = save {
                blocks.push(b);
            }
            if until.is_some_and(|end| Instant::now() >= end) {
                paused = Some((batch, residual, msg));
                return Ok(());
            }
            let x: Vec<_> = blocks.iter().chain([&residual]).collect();
            let y = pipe.mix(&mut e, &x, w.get("ffn_depth_query")?)?;
            let expert_input = pipe.norm(&mut e, w, &y[0], "ffn_norm.weight", msg.as_deref(), 3)?;
            t.ops.scratch.chain(
                &mut e,
                pipe.r,
                d,
                w,
                &expert_input,
                &pipe.pool.status,
                &mut slot.row.raw[3],
            )?;
            live = pipe.pool.v()?;
            batch.dispatch_ffn_commit(
                &mut e,
                pipe.r,
                d,
                &slot.cache(),
                &slot.row.key,
                &slot.row.value,
                slot.row.raw.each_ref(),
                w.taps("ffn_sconv.weight")?,
                &residual,
                &live,
            )?;
            #[cfg(test)]
            if let Some(mut captured) = captured {
                captured.output = Some(live.clone());
                captures.as_mut().unwrap().push(captured);
            }
            Ok(())
        })()
        .with_context(|| {
            format!(
                "visit {logical} physical {} slot {}",
                v.physical, v.cache_slot
            )
        });
        if let Err(error) = encoded {
            prefix.drain()?;
            return Err(error);
        }
        if paused.is_some() {
            break;
        }
        n += 1;
    }
    // Encoding can overlap the prefix; dependent execution cannot proceed on failure.
    prefix.drain()?;
    Ok(Window {
        command: e,
        base,
        n,
        rows: Rows { live, blocks, prev },
        taps,
        paused,
        #[cfg(test)]
        captures,
    })
}

pub(in super::super::super) fn run(
    t: &mut Target<'_>,
    p: &mut Pending,
    count: usize,
    until: Option<Instant>,
    solo: bool,
) -> Result<usize> {
    let plan = VisitPlan::reference().0;
    let deadline = until.filter(|&end| {
        solo && count == VISITS
            && p.emit
            && p.ffn.is_none()
            && p.logical % VISITS == 0
            && t.bank.glp.is_none()
            && t.bank.draft.is_none()
            && t.ops.overlay_inputs.is_none()
            && room(end)
            && !mlx_native::command_buffer_uses_unretained_references()
    });
    let ready = match (p.prepared.take(), deadline) {
        (Some(prepared), Some(end)) => prepared.bind(t, p, end)?,
        _ => None,
    };
    let mut window = if let Some(ready) = ready {
        ready
    } else {
        let d = t.ops.device;
        let init = |v: &Vec<f32>| upload(d, DType::F32, &[1, WIDTH], v);
        let rows = Rows {
            live: init(&p.live)?,
            blocks: p.blocks.iter().map(init).collect::<Result<_>>()?,
            prev: p
                .bank
                .as_ref()
                .map(|bank| bank.iter().map(init).collect::<Result<_>>())
                .transpose()?,
        };
        encode(t, p.logical, p.emit, count, until, rows, None)?
    };
    let next = p.logical + window.n;
    let prepared = if let Some(end) =
        deadline.filter(|&end| window.n == VISITS && next + VISITS <= plan.len() && room(end))
    {
        // Only encode into the other bank. The submitted window keeps its
        // status words, projections and journal until drained and validated.
        window.command.commit();
        let mut running = Prefix(Some(window.command));
        let prepared = Prepared::encode_after(t, next, &window.rows, window.base, end);
        running.drain()?;
        match prepared {
            Ok(next) => next,
            Err(error) => {
                // Preparation is optional. The next resume re-encodes from
                // scratch and reports any error at the responsible visit.
                tracing::debug!(%error, "discarding unsubmitted Inkling window");
                None
            }
        }
    } else {
        window.command.commit_and_wait()?;
        None
    };
    let Window {
        base,
        n,
        paused,
        taps,
        rows: Rows { live, blocks, prev },
        #[cfg(test)]
        captures,
        ..
    } = window;
    let mut trace = Trace::default();
    // The coda precedes extra passes in cache order. Validate in logical
    // order so failures always identify the first affected visit.
    let partial = usize::from(paused.is_some());
    for (i, v) in plan.iter().enumerate().skip(p.logical).take(n + partial) {
        let slot = &mut t.slots[v.cache_slot as usize];
        (|| -> Result<()> {
            slot.row
                .projections(|name, _, dst| check_projection(name, dst.as_logical_slice()?))?;
            check_projection("attn_output.weight", slot.row.raw[2].as_logical_slice()?)?;
            slot.check_gate(&mut trace)?;
            let pool = &t.ops.chain[base + i - p.logical];
            let w = &t.bank.layers[v.physical as usize];
            let complete = i - p.logical < n;
            pool.validate(complete)?;
            if complete {
                moe::check_status(&pool.status, w)?;
            } else {
                let (batch, residual, msg) = paused.as_ref().context("missing paused attention")?;
                slot.residual(w, *batch, residual.as_logical_slice()?, &mut trace)?;
                p.ffn = Some(Attention {
                    residual: floats(residual)?,
                    messages: msg
                        .as_ref()
                        .map(|rows| rows.iter().map(floats).collect::<Result<Vec<_>>>())
                        .transpose()?,
                });
            }
            Ok(())
        })()
        .with_context(|| format!("visit {i} physical {} slot {}", v.physical, v.cache_slot))?;
    }
    #[cfg(test)]
    if let (Some(capture), Some(visits)) = (&mut t.public_capture, captures) {
        for visit in visits {
            capture.device(t.cursor, visit)?;
        }
    }
    if paused.is_none() {
        p.live = floats(&live)?;
    }
    p.blocks = blocks.iter().map(floats).collect::<Result<Vec<_>>>()?;
    p.bank = prev
        .map(|pair| pair.iter().map(floats).collect::<Result<Vec<_>>>())
        .transpose()?;
    for tap in &taps {
        p.taps.push(floats(tap)?);
    }
    p.prepared = prepared;
    p.logical += n;
    Ok(2 * n + partial)
}
