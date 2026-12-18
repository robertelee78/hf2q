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

// A wave owns no sequence history. Repack in scheduler order, even if
// the same width resumes after cancellation or other work on this bank.
#[derive(Default)]
pub(super) struct Scratch {
    experts: moe::Scratch,
    wave: Option<Wave>,
}

struct Wave {
    gates: depth::Gates,
    follow: depth::Follow,
    live: MlxBuffer,
    blocks: [MlxBuffer; 4],
    bank: [MlxBuffer; 2],
}

impl Scratch {
    fn wave(&mut self, d: &MlxDevice, n: usize) -> Result<(&mut Wave, &mut moe::Scratch)> {
        if self.wave.as_ref().is_none_or(|x| x.live.shape()[0] != n) {
            self.wave = None;
            let plane = || alloc(d, DType::F32, &[n, WIDTH]);
            self.wave = Some(Wave {
                gates: depth::Gates::new(d, n)?,
                follow: depth::Follow::new(d, n)?,
                live: plane()?,
                blocks: [plane()?, plane()?, plane()?, plane()?],
                bank: [plane()?, plane()?],
            });
        }
        Ok((self.wave.as_mut().unwrap(), &mut self.experts))
    }
}

impl Wave {
    fn stage(&mut self, row: usize, p: &Pending, blocks: usize, v: Visit) -> Result<()> {
        let copy = |dst: &mut MlxBuffer, src: &[f32]| -> Result<()> {
            ensure!(src.len() == WIDTH, "incorrect joint depth width");
            dst.as_logical_mut_slice::<f32>()?[row * WIDTH..(row + 1) * WIDTH].copy_from_slice(src);
            Ok(())
        };
        ensure!(p.blocks.len() == blocks, "wrong joint depth stack");
        for (dst, src) in self.blocks.iter_mut().zip(&p.blocks) {
            copy(dst, src)?;
        }
        if let Some(a) = &p.ffn {
            copy(&mut self.live, &a.residual)?;
            if v.pass > 1 {
                let message = a
                    .messages
                    .as_deref()
                    .and_then(|x| x.get(3))
                    .context("missing joint FFN message")?;
                self.gates.restore_ffn(row, message)?;
            }
        } else {
            copy(&mut self.live, &p.live)?;
            if v.pass > 1 {
                let prior = p.bank.as_deref().context("missing message bank")?;
                ensure!(prior.len() == 2, "wrong joint message bank");
                for (dst, src) in self.bank.iter_mut().zip(prior) {
                    copy(dst, src)?;
                }
            }
        }
        Ok(())
    }
}

// True only if we also completed the FFN before returning service.
fn attention(
    lanes: &mut [&mut Target<'_>],
    bank: &Bank<'_>,
    w: &Weights,
    v: Visit,
    pair: bool,
    until: Option<Instant>,
) -> Result<bool> {
    let ctl = bank.depth.as_ref().context("missing joint controller")?;
    let mut scratch = bank.joint.borrow_mut();
    let (wave, experts) = scratch.wave(lanes[0].ops.device, lanes.len())?;
    let blocks = (v.physical as usize).div_ceil(6);
    let mut branches = Vec::with_capacity(lanes.len());
    for (i, lane) in lanes.iter_mut().enumerate() {
        let p = lane.pending.as_mut().unwrap();
        let slot = &mut lane.slots[v.cache_slot as usize];
        ensure!(
            slot.matches(v, lane.cursor) && v.physical as usize == w.physical(),
            "wrong joint attention owner"
        );
        p.enter(v)?;
        wave.stage(i, p, blocks, v)?;
        branches.push(Branch {
            slot,
            ops: &mut lane.ops,
            live: &p.live,
        });
    }
    let follow = if pair {
        Some(packed::Follow {
            ctl,
            live: &wave.live,
            depth: &mut wave.follow,
            experts,
            blocks: &wave.blocks[..blocks],
            message: (v.pass > 1).then(|| wave.gates.ffn_message()).transpose()?,
            until,
        })
    } else {
        None
    };
    let (paths, cmd) = wave.gates.encode(
        branches[0].ops,
        ctl,
        w,
        v,
        &wave.blocks[..blocks],
        &wave.live,
        &wave.bank,
        false,
    )?;
    let output = packed::attend(w, &mut branches, paths, cmd, follow)?;
    wave.gates.check(v, false)?;
    let output = match output {
        packed::Output::Split(rows) => rows,
        packed::Output::Joined(rows) => {
            for (lane, result) in lanes.iter_mut().zip(rows) {
                let p = lane.pending.as_mut().unwrap();
                if v.physical % 6 == 0 {
                    p.blocks.push(std::mem::take(&mut p.live));
                }
                p.live = result;
                ensure!(
                    lane.slots[v.cache_slot as usize].cursor() == lane.cursor,
                    "wrong joint FFN position"
                );
                p.logical += 1;
            }
            return Ok(true);
        }
    };
    for (i, (lane, mut result)) in lanes.iter_mut().zip(output).enumerate() {
        let p = lane.pending.as_mut().unwrap();
        if v.physical % 6 == 0 {
            p.blocks.push(std::mem::take(&mut p.live));
        }
        if v.pass > 1 {
            result.messages = Some(wave.gates.lane_messages(i)?);
        }
        p.ffn = Some(result);
    }
    Ok(false)
}

fn experts(lanes: &mut [&mut Target<'_>], bank: &Bank<'_>, w: &Weights, v: Visit) -> Result<()> {
    let ctl = bank.depth.as_ref().context("missing joint controller")?;
    let mut scratch = bank.joint.borrow_mut();
    let (wave, experts) = scratch.wave(lanes[0].ops.device, lanes.len())?;
    let blocks = v.physical as usize / 6 + 1;
    for (i, lane) in lanes.iter().enumerate() {
        wave.stage(i, lane.pending.as_ref().unwrap(), blocks, v)?;
    }
    let (paths, cmd) = wave.gates.encode(
        &lanes[0].ops,
        ctl,
        w,
        v,
        &wave.blocks[..blocks],
        &wave.live,
        &[],
        true,
    )?;
    packed::finish(lanes, w, v, experts, &wave.live, &paths[0], cmd)?;
    wave.gates.check(v, true)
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
    let output = if let Some(head) = w.classifier.as_deref() {
        lanes[0].ops.packed_head(head, rows)?
    } else {
        lanes[0].ops.matrix(w.get("output.weight")?, rows)?
    };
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
            let pair = lanes.len() > 1 && stages - width.stages() >= 2;
            if attention(lanes, &bank, weights, visit, pair, until)? {
                width.experts += 1;
            }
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
