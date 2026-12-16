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

enum Input {
    Stream(usize),
    Gated,
}

fn project_rows(
    w: &Weights,
    branches: &mut [Branch<'_, '_>],
    name: &str,
    input: Input,
    dest: fn(&mut Row) -> &mut MlxBuffer,
) -> Result<()> {
    let rows = branches.iter().map(|b| -> Result<&[f32]> {
        match input {
            Input::Stream(i) => Ok(&b.inputs[if b.inputs.len() == 1 { 0 } else { i }]),
            Input::Gated => Ok(b.slot.row.gated.as_logical_slice()?),
        }
    });
    let output = branches[0].ops.matrix(w.get(name)?, rows)?;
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

pub(in super::super) fn attend(
    w: &Weights,
    branches: &mut [Branch<'_, '_>],
) -> Result<Vec<Attention>> {
    use Input::*;
    let batches = branches
        .iter()
        .map(|b| b.slot.validate(w, &b.inputs, b.live))
        .collect::<Result<Vec<_>>>()?;
    let mut project = |name: &str, input: Input, dest: fn(&mut Row) -> &mut MlxBuffer| {
        project_rows(w, branches, name, input, dest)
    };
    project("attn_q.weight", Stream(0), |r| &mut r.q)?;
    project("attn_rel.weight", Stream(0), |r| &mut r.rel)?;
    project("attn_k.weight", Stream(1), |r| &mut r.raw[0])?;
    project("attn_v.weight", Stream(2), |r| &mut r.raw[1])?;
    if crate::arch::entries::inkling2_loop::GLOBAL.contains(&(w.physical() as u32)) {
        project("attn_k_sconv.weight_proj", Stream(1), |r| {
            &mut r.dynamic.as_mut().unwrap()[0]
        })?;
        project("attn_v_sconv.weight_proj", Stream(2), |r| {
            &mut r.dynamic.as_mut().unwrap()[1]
        })?;
    }
    project("attn_sink.weight", Stream(0), |r| &mut r.sink)?;
    project("attn_gate.weight", Stream(0), |r| &mut r.gate)?;
    let mut trace = Trace::default();
    for (b, &batch) in branches.iter_mut().zip(&batches) {
        b.slot.gate(b.ops, w, batch, &mut trace, None)?;
    }
    project_rows(w, branches, "attn_output.weight", Gated, |r| &mut r.raw[2])?;
    branches
        .iter_mut()
        .zip(batches)
        .map(|(b, batch)| {
            let value = b
                .slot
                .writer(b.ops, w, batch, b.live, false, &mut trace, None)?;
            let residual = b.slot.residual(w, batch, value, &mut trace)?;
            Ok(Attention {
                residual,
                messages: b.messages.take(),
            })
        })
        .collect()
}
