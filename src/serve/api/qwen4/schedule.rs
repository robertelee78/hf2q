//! Up to four requests share each window of the graph. Every request that
//! writes gets its rows. Prompts are read shortest remainder first, but the one
//! that has waited longest goes on after each piece of another.
use super::{
    turn::Turn,
    worker::{Lane, Place},
    GenerationEvent, Job,
};
use crate::inference::models::qwen4exp::forward::{self, allot, Demand, Pace, PROPOSALS};
use crate::input::config_parser::qwen4::LAYERS;
use anyhow::{Context, Result};
use std::{
    sync::atomic::{AtomicBool, Ordering::Acquire},
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

struct Waiting {
    turn: Turn,
    want: Vec<u8>,
}

struct Active {
    turn: Turn,
    place: Place,
}

impl Active {
    fn left(&self) -> usize {
        self.turn.decoder.req.prompt.len().saturating_sub(self.place.cursor)
    }
}

struct Schedule<'a, 'd> {
    lane: &'a mut Lane<'d>,
    waiting: Vec<Waiting>,
    /// In order of arrival.
    active: Vec<Active>,
    pace: Pace,
    /// The last piece passed the prompt that has waited longest.
    passed: bool,
    /// The slots and rows of the window that has stopped between two layers.
    held: Vec<(usize, usize)>,
}

impl Schedule<'_, '_> {
    fn accept(&mut self, job: Job) {
        if let Ok(turn) = job.begin() {
            let req = &turn.decoder.req;
            let want = req.media.ledger(&req.prompt);
            self.waiting.push(Waiting { turn, want });
        }
    }

    /// Give waiting requests a slot, in order of arrival. One that waits for
    /// a shared beginning lets later ones pass.
    fn admit(&mut self, slots: usize) {
        let mut i = 0;
        while i < self.waiting.len() {
            if self.waiting[i].turn.cancelled() {
                self.waiting.remove(i).turn.end(None);
                continue;
            }
            if self.active.len() == slots {
                i += 1;
                continue;
            }
            let Waiting { turn, want } = &self.waiting[i];
            match self.lane.place(&turn.decoder.req, want) {
                Ok(None) => i += 1,
                Ok(Some(place)) => {
                    let mut turn = self.waiting.remove(i).turn;
                    turn.cached = place.cached;
                    turn.ui.assign_slot(place.slot as u32);
                    turn.ui.plan(place.cached);
                    self.active.push(Active { turn, place });
                }
                Err(error) => {
                    tracing::error!("Qwen4 request not started: {error:#}");
                    self.waiting.remove(i).turn.end(None);
                }
            }
        }
    }

    fn finish(&mut self, i: usize, done: Option<GenerationEvent>) {
        let Active { turn, place } = self.active.remove(i);
        if self.held.iter().any(|h| h.0 == place.slot) {
            // The others in its window read these rows again.
            self.held.clear();
            self.lane.graph.abandon();
        }
        let slot = self.lane.conversations.slot(place.slot);
        slot.finish();
        turn.end(done);
        slot.save(false);
    }

    /// Free the slots of clients that have gone.
    fn reap(&mut self) {
        let held = |a: &Active| self.held.iter().any(|h| h.0 == a.place.slot);
        // While others are in its window it ends with that.
        let shared = self.active.iter().any(|a| held(a) && !a.turn.cancelled());
        let gone: Vec<_> = self.active.iter().map(|a| a.turn.cancelled() && !(shared && held(a))).collect();
        for i in (0..self.active.len()).rev() {
            if gone[i] {
                self.finish(i, None);
            }
        }
    }

    /// One window with rows of every request that can go on, or a part of a
    /// long one: it stops between two layers for the answers. An error here
    /// ends the worker.
    fn step(&mut self, shutdown: &AtomicBool) -> Result<()> {
        let start = Instant::now();
        let writing = self.active.iter().any(|a| a.left() == 0);
        // A small question need not wait for a long prompt, but the long one
        // must get on too: every second piece is its own.
        let oldest = self.active.iter().position(|a| a.left() > 0);
        let first = oldest.filter(|_| self.passed);
        let resumed = !self.held.is_empty() && !(writing && self.pace.owes());
        let held = |a: &Active| self.held.iter().find(|h| h.0 == a.place.slot).map_or(0, |h| h.1);
        let lane = &mut *self.lane;
        let parts = lane.graph.parts();
        let mut demand: Vec<_> = self
            .active
            .iter()
            .map(|a| match a.left() {
                _ if !resumed && held(a) > 0 => Demand::Held,
                0 => Demand::Decode(1 + a.place.proposals.len()),
                _ => Demand::Prefill(
                    a.place.cursor - a.place.cached,
                    lane.conversations.slot(a.place.slot).prefill_rows(a.place.cursor, a.left(), false),
                    a.left(),
                ),
            })
            .collect();
        let most = lane.table.charge().envelope.tokens;
        let most = if self.waiting.is_empty() { most } else { most.min(forward::WINDOW) };
        let mut grants = match resumed {
            true => self.active.iter().map(held).collect(),
            false => allot(&demand, first, self.pace.owes(), parts, most)?,
        };
        // Prompts that share a window end it at their marks. One that has it
        // alone reads on, and the graph keeps the state at the mark.
        if let (false, true, Some(i)) = (resumed, lane.graph.keeps(), only(&grants)) {
            let a = &self.active[i];
            if let Demand::Prefill(_, rows, left) = &mut demand[i] {
                *rows = lane.conversations.slot(a.place.slot).prefill_rows(a.place.cursor, *left, true);
                let further = allot(&demand, first, self.pace.owes(), parts, most)?;
                if only(&further) == Some(i) {
                    grants = further;
                }
            }
        }
        let answers = demand.iter().zip(&grants);
        let answer = answers.into_iter().any(|(d, &n)| matches!(d, Demand::Decode(_)) && n > 0);
        if !answer {
            // Also when a picture has to be encoded first: the answers go on.
            if !resumed {
                self.passed = oldest.is_some_and(|i| grants[i] == 0);
            }
            self.pace.read(0.0, false);
        }

        for i in 0..self.active.len() {
            let Active { turn, place } = &mut self.active[i];
            if grants[i] == 0 || resumed {
                continue;
            }
            let req = &turn.decoder.req;
            let rows = place.cursor + grants[i] + PROPOSALS;
            let prompt = req.prompt.len() + PROPOSALS;
            let room = lane.conversations.reserve(lane.device, &mut lane.graph, place.slot, rows, prompt, grants[i]);
            if let Err(error) = room {
                tracing::error!("Qwen4 request failed: no memory for its conversation: {error:#}");
                let text = "this Mac has no memory left for this conversation; try again when other programs have freed some";
                self.finish(i, Some(GenerationEvent::Error(text.into())));
                return Ok(());
            }
            let ready = (|| if matches!(demand[i], Demand::Decode(_)) {
                let last = turn.decoder.generated.last().context("no Qwen4 token")?;
                let mut ids = vec![*last];
                ids.extend(&place.proposals[..grants[i] - 1]);
                req.media.tokens(place.cursor, &ids, &mut place.tokens);
                Ok(true)
            } else {
                let rows = place.cursor..place.cursor + grants[i];
                req.media
                    .tokens(place.cursor, &req.prompt[rows.clone()], &mut place.tokens);
                let next = rows.end..req.prompt.len().min(rows.end + most);
                req.media.tokens(rows.end, &req.prompt[next], &mut place.ahead);
                let slot = lane.conversations.slot(place.slot);
                slot.checkpoint(place.cursor)
                    .and_then(|_| {
                        let stop = || turn.cancelled();
                        lane.vision.gather(&req.media, rows, &mut place.features, &stop)
                    })
            })();
            match ready {
                Ok(true) => (),
                // Its picture is not encoded yet. The others go on meanwhile.
                Ok(false) => grants[i] = 0,
                Err(error) => {
                    if !turn.cancelled() {
                        tracing::warn!("Qwen4 request failed: {error:#}");
                    }
                    self.finish(i, None);
                    return Ok(());
                }
            }
        }
        if grants.iter().all(|&n| n == 0) {
            return Ok(());
        }

        let copies = lane.copies;
        let inside: Vec<_> = self
            .active
            .iter()
            .zip(&grants)
            .map(|(a, &n)| match a.left() {
                0 => 0,
                _ => lane.conversations.slot(a.place.slot).inside(a.place.cursor, n),
            })
            .collect();
        let mut caches = lane.conversations.caches();
        // Rows of one request take time from the others, so several look less
        // far ahead: three tokens for two of them, one for four.
        let far = match grants.iter().filter(|&&n| n > 0).count() {
            1 => PROPOSALS,
            n => 5 - n,
        };
        let mut order = Vec::with_capacity(grants.len());
        let mut lanes = Vec::with_capacity(grants.len());
        let mut turns = Vec::with_capacity(grants.len());
        let mut refused = None;
        for (i, Active { turn, place }) in self.active.iter_mut().enumerate() {
            if grants[i] == 0 {
                continue;
            }
            let next = forward::Lane {
                slot: caches[place.slot].take().context("Qwen4 slot not active")?,
                tokens: &place.tokens,
                media: match demand[i] {
                    Demand::Prefill(..) => place.features.window(),
                    _ => forward::Media::default(),
                },
                pending_limit: lane.pending,
                proposed: match demand[i] {
                    Demand::Decode(_) => Some(grants[i] - 1),
                    _ => {
                        (place.cursor + grants[i] == turn.decoder.req.prompt.len()).then_some(0)
                    }
                },
                draft: far.min(turn.left().saturating_sub(2)),
                keep: inside[i],
                ahead: match demand[i] {
                    Demand::Prefill(..) => &place.ahead,
                    _ => &[],
                },
            };
            // Only this request ends; the others run in the next window.
            if let Err(error) = lane.graph.validate(&next) {
                refused = Some((i, error));
                break;
            }
            lanes.push(next);
            order.push(i);
            turn.window(place.copied, match demand[i] {
                Demand::Decode(_) => &place.proposals[..grants[i] - 1],
                _ => &[],
            });
            turns.push((turn, None));
        }
        if let Some((i, error)) = refused {
            tracing::error!("Qwen4 request failed: {error:#}");
            drop((lanes, turns, caches));
            self.finish(i, None);
            return Ok(());
        }
        let mut sample = |n: usize, row: &mut [f32]| {
            let (turn, end): &mut (&mut Turn, _) = &mut turns[n];
            Ok(match turn.consume(row) {
                Ok((id, None)) => Some((id, if copies { turn.follow() } else { Vec::new() })),
                Ok((_, done)) => {
                    *end = Some(done);
                    None
                }
                Err(error) => {
                    if !turn.cancelled() {
                        tracing::warn!("Qwen4 request failed: {error:#}");
                    }
                    *end = Some(None);
                    None
                }
            })
        };
        let rows = grants.iter().sum();
        let stepped = if answer || !parts {
            lane.graph.step(&mut lanes, &mut lane.table, shutdown, &mut sample)
        } else {
            let from = lane.graph.reached();
            let left = LAYERS - from;
            let layers = if writing { self.pace.layers(rows, left) } else { left };
            let begun = Instant::now();
            let kept = lane.graph.part(&mut lanes, &mut lane.table, shutdown, &mut sample, from + layers);
            if writing && kept.is_ok() {
                self.pace.ran(rows, layers, begun.elapsed().as_secs_f64());
            }
            self.held.clear();
            match kept {
                Ok(Some(kept)) => Ok(kept),
                Ok(None) => {
                    drop((lanes, turns, caches));
                    self.held = self.active.iter().zip(&grants).filter(|(_, &n)| n > 0).map(|(a, &n)| (a.place.slot, n)).collect();
                    self.pace.read(start.elapsed().as_secs_f64(), writing);
                    return Ok(());
                }
                Err(error) => Err(error),
            }
        };
        drop(lanes);
        let kept = match stepped {
            Ok(kept) => kept,
            Err(error) => {
                let forward::Overflow(broken) = error.downcast()?;
                drop((turns, caches));
                if lane.graph.again(rows) {
                    return Ok(());
                }
                // Only these requests end; the others run in the next window.
                for n in broken.into_iter().rev() {
                    tracing::error!("Qwen4 request failed: a number in the model became too large");
                    let text = "Qwen4 cannot answer this request: a number in the model became too large";
                    self.finish(order[n], Some(GenerationEvent::Error(text.into())));
                }
                return Ok(());
            }
        };
        let took = start.elapsed().as_secs_f64();
        match answer {
            true => self.pace.answered(took),
            false => self.pace.read(took, writing),
        }
        let ends: Vec<_> = turns.into_iter().map(|(_, end)| end).collect();
        for ((i, kept), end) in order.into_iter().zip(kept).zip(ends).rev() {
            let Active { place, turn } = &mut self.active[i];
            place.cursor += kept.rows;
            turn.show(place.cursor);
            // A copy may be as long as a draft, and longer once one held.
            let held = place.copied && grants[i] > 1 && kept.rows == grants[i];
            let most = if held { PROPOSALS } else { far };
            (place.proposals, place.copied) = (kept.proposals, kept.copied);
            // More than the answer may have would not fit into the context.
            place.proposals.truncate(most.min(turn.left().saturating_sub(1)));
            let slot = self.lane.conversations.slot(self.active[i].place.slot);
            if let Some(mark) = kept.mark {
                slot.keep(mark);
            }
            slot.grow();
            if let Some(done) = end {
                self.finish(i, done);
            }
        }
        Ok(())
    }

    fn drive(
        &mut self,
        slots: usize,
        jobs: &mut mpsc::Receiver<Job>,
        shutdown: &AtomicBool,
    ) -> Result<()> {
        while !shutdown.load(Acquire) {
            let saved = self.lane.conversations.save(false);
            if self.active.is_empty() && self.waiting.is_empty() {
                if !saved && jobs.is_empty() {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                // Nobody waits: get ready for new conversations.
                let lane = &mut self.lane;
                if jobs.is_empty() && lane.conversations.prepare(lane.device, &mut lane.graph).unwrap_or(false) {
                    continue;
                }
                let Some(job) = jobs.blocking_recv() else {
                    return Ok(());
                };
                self.accept(job);
            }
            while let Ok(job) = jobs.try_recv() {
                self.accept(job);
            }
            self.reap();
            self.admit(slots);
            if !self.active.is_empty() {
                self.step(shutdown)?;
            }
        }
        Ok(())
    }
}

pub(super) fn run(
    lane: &mut Lane<'_>,
    slots: usize,
    mut jobs: mpsc::Receiver<Job>,
    shutdown: &AtomicBool,
) -> Result<()> {
    let mut schedule = Schedule {
        lane,
        waiting: Vec::new(),
        active: Vec::new(),
        pace: Pace::default(),
        passed: false,
        held: Vec::new(),
    };
    let result = schedule.drive(slots, &mut jobs, shutdown);
    jobs.close();
    let waiting = schedule.waiting.into_iter().map(|w| w.turn);
    for turn in waiting.chain(schedule.active.into_iter().map(|a| a.turn)) {
        turn.end(None);
    }
    while let Some(job) = jobs.blocking_recv() {
        if let Ok(turn) = job.begin() {
            turn.end(None);
        }
    }
    // Stopping the server interrupts the window it was reading.
    if shutdown.load(Acquire) {
        return Ok(());
    }
    result.inspect_err(|error| {
        tracing::error!("Qwen4 worker stopped: {error:#}");
        crate::serve::operator_ui::engine_unhealthy(format!("Qwen4 worker stopped: {error:#}"));
    })
}

/// The lane that has the window alone.
fn only(grants: &[usize]) -> Option<usize> {
    let mut lanes = (0..grants.len()).filter(|&i| grants[i] > 0);
    lanes.next().filter(|_| lanes.next().is_none())
}
