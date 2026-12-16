//! One physical body/head row per active lane. Only settled rows publish;
//! pending visits remain behind each lane's destructive-write journal.
pub use super::cache::verify::{verify, Block, Control, End, Verdict};
use super::*;
use sequence::packed::{self, Branch};

#[cfg(test)]
mod proof;

/// Width of the ordered projections, packed experts and head actually run.
/// A partial slice reports only finished work; counts are per joint dispatch,
/// not multiplied by lane count.
#[derive(Debug, Default, serde::Serialize)]
pub struct Width {
    pub rows: usize,
    pub attention: usize,
    pub experts: usize,
    pub head_rows: usize,
}

pub(crate) struct Step {
    pub width: Width,
    pub rows: Poll<Vec<Row>>,
}

impl Width {
    pub(crate) fn stages(&self) -> usize {
        self.attention + self.experts + usize::from(self.head_rows != 0)
    }
}

/// Idle decoders and newly admitted feedback can join the first attention.
pub(crate) fn stage(t: &Target<'_>) -> usize {
    t.pending
        .as_ref()
        .map_or(0, |p| 2 * p.logical + usize::from(p.ffn.is_some()))
}

fn attention(lanes: &mut [&mut Target<'_>], w: &Weights, v: Visit) -> Result<()> {
    let mut trace = Trace::default();
    let mut branches = Vec::with_capacity(lanes.len());
    for lane in lanes.iter_mut() {
        let p = lane.pending.as_mut().unwrap();
        let slot = &mut lane.slots[v.cache_slot as usize];
        ensure!(
            slot.matches(v, lane.cursor) && v.physical as usize == w.physical(),
            "wrong joint attention owner"
        );
        p.enter(v)?;
        let bank = if v.pass > 1 {
            Some(p.bank.as_deref().context("missing message bank")?)
        } else {
            None
        };
        let (inputs, messages) =
            depth::prepare(&mut lane.ops, w, &p.live, &p.blocks, bank, &mut trace)?;
        branches.push(Branch {
            slot,
            ops: &mut lane.ops,
            live: &p.live,
            inputs,
            messages,
        });
    }
    let output = packed::attend(w, &mut branches)?;
    for (lane, result) in lanes.iter_mut().zip(output) {
        let p = lane.pending.as_mut().unwrap();
        if v.physical % 6 == 0 {
            p.blocks.push(std::mem::take(&mut p.live));
        }
        p.ffn = Some(result);
    }
    Ok(())
}

fn experts(lanes: &mut [&mut Target<'_>], bank: &Bank<'_>, w: &Weights, v: Visit) -> Result<()> {
    let mut trace = Trace::default();
    let mut inputs = Vec::with_capacity(lanes.len());
    for lane in lanes.iter_mut() {
        let p = lane.pending.as_ref().unwrap();
        let a = p.ffn.as_ref().unwrap();
        inputs.push(depth::ffn(
            &mut lane.ops,
            w,
            &a.residual,
            &p.blocks,
            a.messages.as_deref(),
            &mut trace,
        )?);
    }
    let out = if lanes.len() == 1 {
        moe::apply(&mut lanes[0].ops, w, &inputs[0], &mut trace)?
    } else {
        bank.joint.borrow_mut().packed(&lanes[0].ops, w, &inputs)?
    };
    ensure!(
        out.len() == lanes.len() * WIDTH,
        "truncated joint expert result"
    );
    for (lane, y) in lanes.iter_mut().zip(out.chunks_exact(WIDTH)) {
        let p = lane.pending.as_mut().unwrap();
        let a = p.ffn.take().unwrap();
        let slot = &mut lane.slots[v.cache_slot as usize];
        p.live = slot.finish(&mut lane.ops, w, &a.residual, y, &mut trace)?;
        ensure!(
            slot.cursor() == lane.cursor && p.live.iter().all(|x| x.is_finite()),
            "wrong joint FFN position"
        );
        p.logical += 1;
    }
    Ok(())
}

fn head(lanes: &mut [&mut Target<'_>], w: &Weights) -> Result<Vec<Row>> {
    for lane in lanes.iter_mut() {
        let p = lane.pending.as_mut().unwrap();
        p.taps
            .push(depth::terminal(&mut lane.ops, w, &p.live, &p.blocks)?);
        ensure!(p.taps.len() == 4, "missing joint captures");
    }
    let rows = lanes
        .iter()
        .map(|t| Ok(t.pending.as_ref().unwrap().taps[3].as_slice()));
    let output = lanes[0].ops.matrix(w.get("output.weight")?, rows)?;
    let logits = output.as_logical_slice::<f32>()?;
    ensure!(output.shape()[1] >= VOCAB, "truncated joint head");
    lanes
        .iter_mut()
        .zip(logits.chunks_exact(output.shape()[1]))
        .map(|(lane, values)| {
            let p = lane.pending.as_mut().unwrap();
            let captures = std::mem::take(&mut p.taps).try_into().unwrap();
            let logits = finish_head(values[..lane.valid].to_vec(), lane.valid)?;
            Ok(Row { logits, captures })
        })
        .collect()
}

fn evaluate(lanes: &mut [&mut Target<'_>], stages: usize, until: Option<Instant>) -> Result<Step> {
    ensure!(
        (1..=4).contains(&lanes.len()) && stages > 0,
        "invalid joint extent"
    );
    let bank = Rc::clone(&lanes[0].bank);
    let first = stage(lanes[0]);
    for t in lanes.iter() {
        ensure!(
            Rc::ptr_eq(&bank, &t.bank)
                && t.valid == VOCAB
                && stage(t) == first
                && t.pending.as_ref().is_some_and(|p| p.emit),
            "incompatible joint lanes"
        );
    }
    let plan = VisitPlan::reference().0;
    let mut width = Width {
        rows: lanes.len(),
        ..Width::default()
    };
    while width.stages() < stages && until.is_none_or(|end| Instant::now() < end) {
        let at = first + width.stages();
        if at == plan.len() * 2 {
            let rows = head(lanes, &bank.shared)?;
            width.head_rows = rows.len();
            ensure!(width.head_rows == width.rows, "missing joint head rows");
            return Ok(Step {
                width,
                rows: Poll::Ready(rows),
            });
        }
        let visit = plan[at / 2];
        let weights = &bank.layers[visit.physical as usize];
        if at % 2 == 0 {
            attention(lanes, weights, visit)?;
            width.attention += 1;
        } else {
            experts(lanes, &bank, weights, visit)?;
            width.experts += 1;
        }
    }
    Ok(Step {
        width,
        rows: Poll::Pending,
    })
}

/// One synchronized wave. A failed shared submission aborts every pending
/// row; per-lane policy rejection is handled by the enclosing transaction.
pub(crate) fn resume(
    lanes: &mut [&mut Target<'_>],
    stages: usize,
    until: Option<Instant>,
) -> Result<Step> {
    let result = mlx_native::metal::objc::rc::autoreleasepool(|| evaluate(lanes, stages, until));
    match result {
        Ok(step) => {
            if step.rows.is_ready() {
                for lane in lanes {
                    let p = lane.pending.take().unwrap();
                    lane.state
                        .publish(&mut lane.slots, &mut lane.cursor, p.input);
                }
            }
            Ok(step)
        }
        Err(error) => {
            let mut rollback = Ok(());
            for lane in lanes.iter_mut().filter(|t| t.pending.is_some()) {
                rollback = rollback.and(lane.cancel_row());
            }
            rollback.with_context(|| format!("joint rollback after {error:#}"))?;
            Err(error)
        }
    }
}
