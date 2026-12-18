//! Stateless projections share an ordered matmul. Each sequence still owns
//! all attention history and carries, even when two positions coincide.
use super::*;

pub(in super::super) struct Branch<'a, 'd> {
    pub(in super::super) ops: &'a mut Ops<'d>,
    pub(in super::super) slot: &'a mut Slot,
    pub(in super::super) live: &'a [f32],
}

type Field = fn(&mut Row) -> &mut MlxBuffer;

// Each packed root has one disjoint view per lane. The originals stay
// here during encoding so a failed submission can always restore the slots.
struct Plane {
    field: Field,
    history: bool,
    rows: Vec<MlxBuffer>,
}

impl Plane {
    fn new(data: &MlxBuffer, template: &mut Row, history: bool, field: Field) -> Result<Self> {
        let width = data.shape()[1];
        let shape = field(template).shape();
        let rows = (0..data.shape()[0])
            .map(|i| {
                Ok(data
                    .slice_view((4 * i * width) as u64, width)
                    .with_shape(shape.to_vec())?)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            field,
            rows,
            history,
        })
    }

    fn swap(&mut self, branches: &mut [Branch<'_, '_>]) {
        for (b, view) in branches.iter_mut().zip(&mut self.rows) {
            std::mem::swap((self.field)(&mut b.slot.row), view);
        }
    }
}

pub(in super::super) struct Follow<'a> {
    pub(in super::super) ctl: &'a state::ordered::gate::Controller,
    pub(in super::super) depth: &'a mut depth::Follow,
    pub(in super::super) experts: &'a mut moe::Scratch,
    pub(in super::super) blocks: &'a [MlxBuffer],
    pub(in super::super) live: &'a MlxBuffer,
    pub(in super::super) message: Option<MlxBuffer>,
    pub(in super::super) until: Option<Instant>,
}
pub(in super::super) enum Output {
    Split(Vec<Attention>),
    Joined(Vec<Vec<f32>>),
}
fn row(plane: &MlxBuffer, i: usize) -> Result<MlxBuffer> {
    Ok(plane
        .slice_view((4 * i * WIDTH) as u64, WIDTH)
        .with_shape(vec![1, WIDTH])?)
}

// The FFN projection is packed, but its writer owns one history per slot.
// Restore that slot's raw plane even when encoding the writer fails.
fn write_expert(
    slot: &mut Slot,
    ops: &Ops<'_>,
    w: &Weights,
    batch: state::Batch,
    write: &mut native::Writeback,
    mut view: MlxBuffer,
    e: &mut mlx_native::CommandEncoder,
) -> Result<()> {
    std::mem::swap(&mut slot.row.raw[3], &mut view);
    let result = slot.encode_writer(ops, w, batch, write, true, false, e);
    std::mem::swap(&mut slot.row.raw[3], &mut view);
    result
}

pub(in super::super) fn attend(
    w: &Weights,
    branches: &mut [Branch<'_, '_>],
    paths: &[depth::Gate],
    mut e: mlx_native::CommandEncoder,
    follow: Option<Follow<'_>>,
) -> Result<Output> {
    let batches = branches
        .iter()
        .map(|b| b.slot.visit_batch(w, b.live))
        .collect::<Result<Vec<_>>>()?;
    let d = branches[0].ops.device;
    let n = branches.len();
    let (q, k, v) = match paths {
        [q] => (&q.result, &q.result, &q.result),
        [q, k, v] => (&q.result, &k.result, &v.result),
        _ => anyhow::bail!("unexpected joint gate count"),
    };
    let registry = branches[0].ops.registry;
    let mut registry = registry.borrow_mut();
    let global = branches[0].slot.owner.global;
    let template = &mut branches[0].slot.row;
    let mut planes = Vec::with_capacity(if global { 10 } else { 8 });
    let mut project =
        |name: &'static str, src: &MlxBuffer, history: bool, field: Field| -> Result<()> {
            let weight = w.get(name)?;
            let out = alloc(d, DType::F32, &[n, weight.shape()[0]])?;
            state::dispatch_ordered_projection(&mut e, &mut registry, d, src, weight, &out)?;
            planes.push(Plane::new(&out, template, history, field)?);
            Ok(())
        };
    project("attn_q.weight", q, false, |r| &mut r.q)?;
    project("attn_rel.weight", q, false, |r| &mut r.rel)?;
    project("attn_k.weight", k, true, |r| &mut r.raw[0])?;
    project("attn_v.weight", v, true, |r| &mut r.raw[1])?;
    if global {
        project("attn_k_sconv.weight_proj", k, false, |r| {
            &mut r.dynamic.as_mut().unwrap()[0]
        })?;
        project("attn_v_sconv.weight_proj", v, false, |r| {
            &mut r.dynamic.as_mut().unwrap()[1]
        })?;
    }
    project("attn_sink.weight", q, false, |r| &mut r.sink)?;
    project("attn_gate.weight", q, false, |r| &mut r.gate)?;

    drop(registry);
    let weight = w.get("attn_output.weight")?;
    let gated = alloc(d, DType::F32, &[n, weight.shape()[1]])?;
    let output = alloc(d, DType::F32, &[n, WIDTH])?;
    planes.push(Plane::new(&gated, template, false, |r| &mut r.gated)?);
    planes.push(Plane::new(&output, template, true, |r| &mut r.raw[2])?);
    for plane in &mut planes {
        plane.swap(branches);
    }
    let mut trace = Trace::default();
    let result = (|| -> Result<_> {
        for (b, &batch) in branches.iter_mut().zip(&batches) {
            b.slot
                .encode_attention(d, &mut b.ops.registry.borrow_mut(), &mut e, w, batch)?;
        }
        state::dispatch_ordered_projection(
            &mut e,
            &mut branches[0].ops.registry.borrow_mut(),
            d,
            &gated,
            weight,
            &output,
        )?;
        let writes = branches
            .iter()
            .zip(&batches)
            .enumerate()
            .map(|(i, (b, &batch))| {
                let mut write = if let Some(f) = &follow {
                    native::Writeback::into_plane(row(f.live, i)?, row(&f.depth.residual, i)?)
                } else {
                    native::Writeback::row(b.ops.device, b.live)?
                };
                b.slot
                    .encode_writer(b.ops, w, batch, &mut write, false, false, &mut e)?;
                Ok(write)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut finished = Vec::new();
        if let Some(f) = follow.filter(|f| f.until.is_none_or(|end| Instant::now() < end)) {
            let input = f.depth.encode(
                &mut e,
                branches[0].ops,
                f.ctl,
                w,
                f.blocks,
                f.live,
                f.message.as_ref(),
            )?;
            let (raw, status) = f.experts.packed(branches[0].ops, w, input, &mut e)?;
            finished.reserve_exact(n);
            for (i, (b, &batch)) in branches.iter_mut().zip(&batches).enumerate() {
                let mut write = native::Writeback::new(d, row(&f.depth.residual, i)?)?;
                write_expert(b.slot, b.ops, w, batch, &mut write, row(raw, i)?, &mut e)?;
                finished.push(write);
            }
            e.commit_and_wait()?;
            finite("residual", f.depth.residual.as_logical_slice()?)?;
            f.depth.check()?;
            moe::check_status(status, w)?;
        } else {
            e.commit_and_wait()?;
        }
        for path in paths {
            path.check()?;
        }

        for b in branches.iter_mut() {
            b.slot
                .row
                .projections(|name, _, dst| check_projection(name, dst.as_logical_slice()?))?;
            check_projection("attn_output.weight", b.slot.row.raw[2].as_logical_slice()?)?;
            b.slot.check_gate(&mut trace)?;
        }
        Ok((writes, finished))
    })();
    for plane in &mut planes {
        plane.swap(branches);
    }
    let (writes, finished) = result?;
    // Joined writers have already committed the packed K, V and raw rings
    // behind the row journal. Only a split visit needs per-slot history.
    if !finished.is_empty() {
        let mut rows = Vec::with_capacity(n);
        for (b, write) in branches.iter_mut().zip(finished) {
            b.slot
                .finish_output(write.result.as_logical_slice()?, &mut trace)?;
            rows.push(floats(&write.result)?);
        }
        return Ok(Output::Joined(rows));
    }
    // Only K, V and the projected attention output survive to FFN commit.
    // Both the convolution and the history writer round raw F32 to BF16.
    for plane in planes.iter().filter(|p| p.history) {
        for (b, src) in branches.iter_mut().zip(&plane.rows) {
            (plane.field)(&mut b.slot.row)
                .as_logical_mut_slice::<f32>()?
                .copy_from_slice(src.as_logical_slice::<f32>()?);
        }
    }
    branches
        .iter_mut()
        .zip(batches)
        .zip(writes)
        .map(|((b, batch), write)| {
            let residual = floats(&write.result)?;
            b.slot.residual(w, batch, &residual, &mut trace)?;
            Ok(Attention {
                residual,
                messages: None,
            })
        })
        .collect::<Result<_>>()
        .map(Output::Split)
}

pub(in super::super) fn finish(
    lanes: &mut [&mut Target<'_>],
    w: &Weights,
    v: Visit,
    experts: &mut moe::Scratch,
    live: &MlxBuffer,
    gate: &depth::Gate,
    mut e: mlx_native::CommandEncoder,
) -> Result<()> {
    let index = v.cache_slot as usize;
    let mut trace = Trace::default();
    let mut writes = Vec::with_capacity(lanes.len());
    // A single-lane reservation owns only the lane's own expert workspace.
    if let [lane] = lanes {
        let mut write = native::Writeback::new(lane.ops.device, row(live, 0)?)?;
        lane.slots[index].experts(
            &mut lane.ops,
            w,
            &mut write,
            depth::Ffn::Gated(gate, e),
            &mut trace,
        )?;
        writes.push(write);
    } else {
        let (raw, status) = experts.packed(&lanes[0].ops, w, &gate.result, &mut e)?;
        for (i, lane) in lanes.iter_mut().enumerate() {
            let residual = &lane
                .pending
                .as_ref()
                .unwrap()
                .ffn
                .as_ref()
                .unwrap()
                .residual;
            let slot = &mut lane.slots[index];
            let batch = slot.pending_batch(w, residual)?;
            let mut write = native::Writeback::new(lane.ops.device, row(live, i)?)?;
            write_expert(slot, &lane.ops, w, batch, &mut write, row(raw, i)?, &mut e)?;
            writes.push(write);
        }
        e.commit_and_wait()?;
        gate.check()?;
        moe::check_status(status, w)?;
        for (lane, write) in lanes.iter_mut().zip(&writes) {
            lane.slots[index].finish_output(write.result.as_logical_slice()?, &mut trace)?;
        }
    }
    for (lane, write) in lanes.iter_mut().zip(writes) {
        let p = lane.pending.as_mut().unwrap();
        p.live = floats(&write.result)?;
        ensure!(
            lane.slots[index].cursor() == lane.cursor,
            "wrong joint FFN position"
        );
        p.ffn = None;
        p.logical += 1;
    }
    Ok(())
}
