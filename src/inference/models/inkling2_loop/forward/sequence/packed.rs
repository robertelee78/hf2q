//! Stateless projections share an ordered matmul. Each sequence still owns
//! all attention history and carries, even when two positions coincide.
use super::*;

pub(in super::super) struct Branch<'a, 'd> {
    pub(in super::super) ops: &'a mut Ops<'d>,
    pub(in super::super) slot: &'a mut Slot,
    pub(in super::super) inputs: Vec<Vec<f32>>,
    pub(in super::super) live: &'a [f32],
    pub(in super::super) messages: Option<Vec<Vec<f32>>>,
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

pub(in super::super) fn attend(
    w: &Weights,
    branches: &mut [Branch<'_, '_>],
) -> Result<Vec<Attention>> {
    let batches = branches
        .iter()
        .map(|b| b.slot.validate(w, &b.inputs, b.live))
        .collect::<Result<Vec<_>>>()?;
    let d = branches[0].ops.device;
    let n = branches.len();
    let pack = |i: usize| -> Result<_> {
        let mut plane = alloc(d, DType::F32, &[n, WIDTH])?;
        for (dst, b) in plane
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(WIDTH)
            .zip(branches.iter())
        {
            dst.copy_from_slice(&b.inputs[i]);
        }
        Ok(plane)
    };
    let q = pack(0)?;
    let kv = if branches[0].inputs.len() == 3 {
        Some([pack(1)?, pack(2)?])
    } else {
        None
    };
    let (k, v) = kv.as_ref().map_or((&q, &q), |[k, v]| (k, v));

    let mut e = d.command_encoder()?;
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
    project("attn_q.weight", &q, false, |r| &mut r.q)?;
    project("attn_rel.weight", &q, false, |r| &mut r.rel)?;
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
    project("attn_sink.weight", &q, false, |r| &mut r.sink)?;
    project("attn_gate.weight", &q, false, |r| &mut r.gate)?;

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
            .map(|(b, &batch)| {
                let mut write = native::Writeback::row(b.ops.device, b.live)?;
                b.slot
                    .encode_writer(b.ops, w, batch, &mut write, false, false, &mut e)?;
                Ok(write)
            })
            .collect::<Result<Vec<_>>>()?;
        e.commit_and_wait()?;

        for b in branches.iter_mut() {
            b.slot
                .row
                .projections(|name, _, dst| check_projection(name, dst.as_logical_slice()?))?;
            check_projection("attn_output.weight", b.slot.row.raw[2].as_logical_slice()?)?;
            b.slot.check_gate(&mut trace)?;
        }
        Ok(writes)
    })();
    for plane in &mut planes {
        plane.swap(branches);
    }
    let writes = result?;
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
                messages: b.messages.take(),
            })
        })
        .collect()
}

pub(in super::super) fn finish(
    lanes: &mut [&mut Target<'_>],
    w: &Weights,
    v: Visit,
    out: &[f32],
    trace: &mut Trace,
) -> Result<()> {
    let mut e = lanes[0].ops.device.command_encoder()?;
    let mut writes = Vec::with_capacity(lanes.len());
    let index = v.cache_slot as usize;
    for (lane, y) in lanes.iter_mut().zip(out.chunks_exact(WIDTH)) {
        let p = lane.pending.as_ref().unwrap();
        let residual = &p.ffn.as_ref().unwrap().residual;
        let slot = &mut lane.slots[index];
        let batch = slot.stage_output(w, residual, y)?;
        let mut write = native::Writeback::row(lane.ops.device, residual)?;
        slot.encode_writer(&lane.ops, w, batch, &mut write, true, false, &mut e)?;
        writes.push(write);
    }
    e.commit_and_wait()?;
    for (lane, write) in lanes.iter_mut().zip(writes) {
        let p = lane.pending.as_mut().unwrap();
        let slot = &mut lane.slots[index];
        let result = floats(&write.result)?;
        slot.finish_output(&result, trace)?;
        p.live = result;
        ensure!(slot.cursor() == lane.cursor, "wrong joint FFN position");
        p.ffn = None;
        p.logical += 1;
    }
    Ok(())
}
