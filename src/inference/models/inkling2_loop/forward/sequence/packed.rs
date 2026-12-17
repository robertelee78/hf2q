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

type Plane = fn(&mut Row) -> &mut MlxBuffer;

fn scatter(
    branches: &mut [Branch<'_, '_>],
    name: &str,
    output: &MlxBuffer,
    dest: Plane,
) -> Result<()> {
    let values = output.as_logical_slice::<f32>()?;
    finite(name, values)?;
    let width = output.shape()[1];
    for (b, src) in branches.iter_mut().zip(values.chunks_exact(width)) {
        let out = dest(&mut b.slot.row).as_logical_mut_slice::<f32>()?;
        ensure!(out.len() == width, "wrong packed {name} extent");
        for (dst, &v) in out.iter_mut().zip(src) {
            *dst = bf(v);
        }
    }
    Ok(())
}

// One command per packed projection wave, independent of lane count and
// global/local mode. Retain all input and output roots through the fence.
fn project_inputs(w: &Weights, branches: &mut [Branch<'_, '_>]) -> Result<()> {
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
    let mut outputs = Vec::with_capacity(8);
    let mut e = d.command_encoder()?;
    let mut registry = branches[0].ops.registry.borrow_mut();
    let mut project = |name: &'static str, src: &MlxBuffer, dest: Plane| -> Result<()> {
        let weight = w.get(name)?;
        let out = alloc(d, DType::F32, &[n, weight.shape()[0]])?;
        state::dispatch_ordered_projection(&mut e, &mut registry, d, src, weight, &out)?;
        outputs.push((name, out, dest));
        Ok(())
    };
    project("attn_q.weight", &q, |r| &mut r.q)?;
    project("attn_rel.weight", &q, |r| &mut r.rel)?;
    project("attn_k.weight", k, |r| &mut r.raw[0])?;
    project("attn_v.weight", v, |r| &mut r.raw[1])?;
    if branches[0].slot.owner.global {
        project("attn_k_sconv.weight_proj", k, |r| {
            &mut r.dynamic.as_mut().unwrap()[0]
        })?;
        project("attn_v_sconv.weight_proj", v, |r| {
            &mut r.dynamic.as_mut().unwrap()[1]
        })?;
    }
    project("attn_sink.weight", &q, |r| &mut r.sink)?;
    project("attn_gate.weight", &q, |r| &mut r.gate)?;
    drop(registry);
    e.commit_and_wait()?;
    for (name, out, dest) in outputs {
        scatter(branches, name, &out, dest)?;
    }
    Ok(())
}

fn gate(
    w: &Weights,
    branches: &mut [Branch<'_, '_>],
    batches: &[state::Batch],
    trace: &mut Trace,
) -> Result<()> {
    let d = branches[0].ops.device;
    let mut e = d.command_encoder()?;
    for (b, &batch) in branches.iter_mut().zip(batches) {
        b.slot
            .encode_attention(d, &mut b.ops.registry.borrow_mut(), &mut e, w, batch)?;
    }
    e.commit_and_wait()?;
    for b in branches {
        b.slot.check_gate(trace)?;
    }
    Ok(())
}

pub(in super::super) fn attend(
    w: &Weights,
    branches: &mut [Branch<'_, '_>],
) -> Result<Vec<Attention>> {
    let batches = branches
        .iter()
        .map(|b| b.slot.validate(w, &b.inputs, b.live))
        .collect::<Result<Vec<_>>>()?;
    project_inputs(w, branches)?;
    let mut trace = Trace::default();
    gate(w, branches, &batches, &mut trace)?;
    let rows = branches
        .iter()
        .map(|b| Ok(b.slot.row.gated.as_logical_slice::<f32>()?));
    let output = branches[0].ops.matrix(w.get("attn_output.weight")?, rows)?;
    scatter(branches, "attn_output.weight", &output, |r| &mut r.raw[2])?;
    let mut e = branches[0].ops.device.command_encoder()?;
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
