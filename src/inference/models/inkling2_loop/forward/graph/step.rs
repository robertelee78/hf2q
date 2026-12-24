//! One step of the writing graph: run a window, then let each of its
//! conversations advance, or put it back as it was.
use super::*;

/// Command buffers in the order they were sent. All of them end before the
/// window does, also after an error: the caches must be quiet for a restore.
pub(super) struct Pass<'a> {
    device: &'a MlxDevice,
    pub(super) encoder: CommandEncoder,
    sent: Vec<CommandEncoder>,
}

impl<'a> Pass<'a> {
    pub(super) fn new(device: &'a MlxDevice) -> Result<Self> {
        Ok(Self {
            device,
            encoder: device.command_encoder()?,
            sent: Vec::new(),
        })
    }

    pub(super) fn send(&mut self) -> Result<()> {
        let next = self.device.command_encoder()?;
        let mut command = std::mem::replace(&mut self.encoder, next);
        command.commit();
        self.sent.push(command);
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        self.encoder.commit();
        let mut result = Ok(());
        for command in std::mem::take(&mut self.sent) {
            result = result.and(command.wait_until_completed());
        }
        result = result.and(self.encoder.wait_until_completed());
        Ok(result?)
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        for command in &self.sent {
            let _ = command.wait_until_completed();
        }
    }
}

/// How one conversation left a window.
pub(crate) enum Outcome {
    /// The row counts. A prompt row that asks for no scores has none.
    Done(Option<Row>),
    /// Cancelled meanwhile: the conversation is as it was before the row.
    Dropped,
    /// This conversation cannot write this row; it is as it was before.
    Failed(anyhow::Error),
}

fn forward(lanes: &[&mut Target<'_>], stop: Option<Stop>) -> Result<usize> {
    let bank = Rc::clone(&lanes[0].bank);
    ensure!(
        lanes.iter().all(|t| Rc::ptr_eq(&bank, &t.bank)),
        "Inkling window over two models"
    );
    let worker = (lanes[0].ops.device, lanes[0].ops.registry);
    let mut graph = bank.graph.borrow_mut();
    mlx_native::metal::objc::rc::autoreleasepool(|| graph.forward(worker, &bank, lanes, stop))
}

/// Run the pending row of every lane as one window. A cancelled lane drops
/// only its own row. If a window of several fails, all are restored and each
/// runs once more alone, so that a fault stays with its conversation.
pub(crate) fn step(
    lanes: &mut [&mut Target<'_>],
    cancelled: &mut dyn FnMut(usize) -> bool,
) -> Result<Vec<Outcome>> {
    match forward(lanes, None) {
        Ok(_) => settle(lanes, cancelled),
        Err(error) if lanes.len() == 1 && lanes[0].proposes() => {
            // A proposal must never cost the row that is certain.
            eprintln!("Inkling: a step with proposals failed and is repeated without: {error:#}");
            lanes[0].pending.as_mut().unwrap().proposals.clear();
            step(lanes, cancelled)
        }
        Err(error) if lanes.len() == 1 => {
            lanes[0]
                .cancel_row()
                .with_context(|| format!("restore after {error:#}"))?;
            Ok(vec![Outcome::Failed(error)])
        }
        Err(error) => {
            eprintln!(
                "Inkling: a step for {} conversations failed and is repeated one by one: {error:#}",
                lanes.len()
            );
            for lane in lanes.iter_mut() {
                lane.state
                    .abort(&mut lane.slots, lane.cursor)
                    .with_context(|| format!("restore after {error:#}"))?;
            }
            let mut outcomes = Vec::with_capacity(lanes.len());
            for (i, lane) in lanes.iter_mut().enumerate() {
                lane.state.begin(&lane.slots, lane.cursor)?;
                outcomes.append(&mut step(&mut [&mut **lane], &mut |_| cancelled(i))?);
            }
            Ok(outcomes)
        }
    }
}

fn settle(
    lanes: &mut [&mut Target<'_>],
    cancelled: &mut dyn FnMut(usize) -> bool,
) -> Result<Vec<Outcome>> {
    let bank = Rc::clone(&lanes[0].bank);
    let graph = bank.graph.borrow();
    // Read all scores first: nothing below can fail for one lane after
    // another lane has advanced, except the restore of a cancelled one.
    let fresh = lanes.iter().any(|lane| lane.proposes());
    let mut rows = Vec::with_capacity(lanes.len());
    let mut at = 0;
    for lane in lanes.iter() {
        let pending = lane.pending.as_ref().context("no pending Inkling row")?;
        let row = pending.emit.then(|| graph.row(at, lane.valid));
        rows.push((at, row.transpose()?));
        at += 1 + pending.proposals.len();
    }
    let drops: Vec<_> = (0..lanes.len()).map(cancelled).collect();
    let mut outcomes = Vec::with_capacity(lanes.len());
    for ((lane, (at, row)), drop) in lanes.iter_mut().zip(rows).zip(drops) {
        if drop {
            outcomes.push(Outcome::Dropped);
            continue;
        }
        let pending = lane.pending.take().context("no pending Inkling row")?;
        if fresh {
            graph.copy_row(&mut lane.slots, lane.cursor, at)?;
        }
        let kept = draft::Kept { first: at, rows: 1 };
        lane.kept = Some((graph.window, kept));
        lane.ahead = Ahead {
            window: graph.window,
            next: at + 1,
            tokens: pending.proposals.into_iter().map(|p| p.0).collect(),
        };
        lane.state
            .publish(&mut lane.slots, &mut lane.cursor, pending.input);
        outcomes.push(Outcome::Done(row));
    }
    for (lane, outcome) in lanes.iter_mut().zip(&outcomes) {
        if matches!(outcome, Outcome::Dropped) {
            lane.cancel_row()?;
        }
    }
    Ok(outcomes)
}

/// Rows that the last window computed for proposed tokens. They wait in the
/// buffers of the graph, and the next window replaces them.
#[derive(Default)]
pub(in super::super) struct Ahead {
    window: u64,
    next: usize,
    tokens: std::collections::VecDeque<u32>,
}

impl Graph {
    /// Row `at` of the last window becomes the row at `position` of a cache.
    fn copy_row(&self, slots: &mut [Slot], position: usize, at: usize) -> Result<()> {
        let rows = self.fresh_rows;
        ensure!(at < rows, "lost Inkling row");
        for (slot, fresh) in slots.iter_mut().zip(&self.fresh) {
            let fresh = fresh.as_slice::<u16>()?;
            let kv = position % slot.capacity();
            let planes = [&mut slot.keys, &mut slot.values]
                .into_iter()
                .chain(&mut slot.history);
            let mut start = 0;
            for (i, plane) in planes.enumerate() {
                let width = if i < 4 { KV } else { WIDTH };
                let to = if i < 2 { kv } else { position % 4 } * width;
                let from = start + at * width;
                plane.as_logical_mut_slice::<u16>()?[to..to + width]
                    .copy_from_slice(&fresh[from..from + width]);
                start += rows * width;
            }
        }
        Ok(())
    }
}

impl Target<'_> {
    /// Proof-only: committed live cells, excluding speculative/stale ring cells.
    pub(crate) fn proof_state(&self, out: &mut impl std::io::Write) -> Result<()> {
        out.write_all(&(self.cursor as u64).to_le_bytes())?;
        out.write_all(&(self.slots.len() as u64).to_le_bytes())?;
        for slot in &self.slots {
            out.write_all(&(slot.proof_cursor() as u64).to_le_bytes())?;
            let mut result = Ok(());
            slot.capture(self.cursor, false, |part| {
                if result.is_ok() {
                    result = (|| -> std::io::Result<()> {
                        out.write_all(&(part.len() as u64).to_le_bytes())?;
                        for value in part {
                            out.write_all(&value.to_le_bytes())?;
                        }
                        Ok(())
                    })();
                }
            })?;
            result?;
        }
        Ok(())
    }

    fn proposes(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|p| !p.proposals.is_empty())
    }

    /// Tokens that may follow the pending row. The same window computes
    /// their rows; `follow` takes those that turn out right.
    #[allow(dead_code)] // The drafter calls it.
    pub(crate) fn propose(&mut self, tokens: &[u32]) -> Result<()> {
        let room = self.capacity - self.cursor - 1;
        let mut proposals = Vec::with_capacity(tokens.len().min(room));
        for &token in tokens.iter().take(room) {
            ensure!((token as usize) < self.valid, "invalid Inkling proposal");
            proposals.push((token, self.embedding(token as usize)?));
        }
        let pending = self.pending.as_mut().context("no pending Inkling row")?;
        ensure!(pending.emit, "a proposal needs the scores before it");
        pending.proposals = proposals;
        Ok(())
    }

    /// The row of `token`, if the last window computed it as the next one.
    /// The conversation then stands after it, as after a row of its own.
    pub(crate) fn follow(&mut self, token: u32) -> Result<Option<Row>> {
        let bank = Rc::clone(&self.bank);
        let graph = bank.graph.borrow();
        let next = self.ahead.tokens.pop_front();
        if next != Some(token) || self.ahead.window != graph.window {
            self.ahead = Ahead::default();
            return Ok(None);
        }
        let at = self.ahead.next;
        let row = graph.row(at, self.valid)?;
        self.state.check(&self.slots, self.cursor)?;
        self.state.begin(&self.slots, self.cursor)?;
        graph.copy_row(&mut self.slots, self.cursor, at)?;
        self.state
            .publish(&mut self.slots, &mut self.cursor, InputKey::Text(token));
        self.ahead.next += 1;
        if let Some((_, kept)) = &mut self.kept {
            kept.rows += 1;
        }
        Ok(Some(row))
    }

    /// The pending row alone.
    pub(in super::super) fn finish_row(&mut self) -> Result<Option<Row>> {
        match step(&mut [self], &mut |_| false)?.pop() {
            Some(Outcome::Done(row)) => Ok(row),
            Some(Outcome::Failed(error)) => Err(error),
            _ => unreachable!("one row, not cancelled"),
        }
    }

    /// What a control vector at `logical` would act on, for the pending row.
    /// The row never counts.
    pub(in super::super) fn capture_row(
        &mut self,
        logical: usize,
        writer: bool,
    ) -> Result<Vec<f32>> {
        let stop = Stop {
            visits: logical + 1,
            writer,
        };
        let values = forward(&[&mut *self], Some(stop)).and_then(|plane| {
            let graph = self.bank.graph.borrow();
            Ok(graph.planes[plane].as_slice::<f32>()?[..WIDTH].to_vec())
        });
        self.cancel_row()?;
        values
    }
}

impl Target<'_> {
    /// Scores of the last row of a prompt tile, from its blocks and its live
    /// row, in the order in which the head blends them.
    pub(in super::super) fn scores(&mut self, sources: &[Vec<f32>]) -> Result<Row> {
        ensure!(
            (1..=5).contains(&sources.len()),
            "invalid Inkling depth stack"
        );
        let d = self.ops.device;
        let r = &mut *self.ops.registry.borrow_mut();
        let mut graph = self.bank.graph.borrow_mut();
        graph.window += 1; // replaces the rows of the last one
        graph.status.as_mut_slice::<u32>()?[0] = 0;
        for (plane, source) in graph.planes.iter_mut().zip(sources) {
            plane.as_mut_slice::<f32>()?[..WIDTH].copy_from_slice(source);
        }
        let blocks: Vec<_> = (0..sources.len() - 1).collect();
        let live = blocks.len();
        let mut pass = Pass::new(d)?;
        graph.head(
            &mut pass.encoder,
            r,
            d,
            &self.bank,
            1,
            &blocks,
            live,
            self.valid,
        )?;
        pass.finish()?;
        graph.check()?;
        graph.row(0, self.valid)
    }
}
