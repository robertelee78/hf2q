//! Up to four requests take turns on one graph. Prompts are mostly read
//! shortest remainder first; when some requests already write, reading and writing get
//! equal time, so neither a new agent nor a running one is starved.
use super::{
    turn::Turn,
    worker::{Lane, Place},
    GenerationEvent, Job,
};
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
    /// Prompt windows read so far.
    windows: usize,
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
                    self.active.push(Active { turn, place });
                }
                Err(error) => {
                    tracing::error!(%error, "Qwen4 request not started");
                    self.waiting.remove(i).turn.end(None);
                }
            }
        }
    }

    fn finish(&mut self, i: usize, done: Option<GenerationEvent>) {
        let Active { turn, place } = self.active.remove(i);
        let slot = self.lane.conversations.slot(place.slot);
        slot.finish();
        turn.end(done);
        slot.save();
    }

    /// Free the slots of clients that have gone.
    fn reap(&mut self) {
        for i in (0..self.active.len()).rev() {
            if self.active[i].turn.cancelled() {
                self.finish(i, None);
            }
        }
    }

    /// The prompt to read next: the shortest remainder, so a small question
    /// need not wait for a long one, but every fourth window goes to the one
    /// that has waited longest.
    fn reader(&mut self) -> Option<usize> {
        self.windows += 1;
        let mut reading = (0..self.active.len()).filter(|&i| self.active[i].left() > 0);
        if self.windows % 4 == 0 {
            reading.next()
        } else {
            reading.min_by_key(|&i| self.active[i].left())
        }
    }

    /// One window for one request. An error here ends the worker.
    fn advance(&mut self, i: usize) -> Result<()> {
        let Active { turn, place } = &mut self.active[i];
        let result = (|| {
            let req = &turn.decoder.req;
            if place.cursor < req.prompt.len() {
                if !self.lane.prefill(place, req, &|| turn.cancelled())? {
                    return Ok(None);
                }
            } else {
                let id = *turn.decoder.generated.last().context("no Qwen4 token")?;
                self.lane.decode(place, id, req)?;
            }
            turn.consume(&mut self.lane.logits)
        })();
        match result {
            Ok(None) => (),
            Ok(done) => self.finish(i, done),
            Err(error) if self.lane.fatal => return Err(error),
            Err(error) => {
                if !turn.cancelled() {
                    tracing::warn!(%error, "Qwen4 request failed");
                }
                self.finish(i, None);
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
        // Reading time not yet matched by writing time.
        let mut owed = Duration::ZERO;
        while !shutdown.load(Acquire) {
            if self.active.is_empty() && self.waiting.is_empty() {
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
            let writers = self.active.iter().filter(|a| a.left() == 0).count();
            let start = Instant::now();
            if writers > 0 && (owed > Duration::ZERO || writers == self.active.len()) {
                for i in (0..self.active.len()).rev() {
                    if self.active[i].left() == 0 {
                        self.advance(i)?;
                    }
                }
                owed = owed.saturating_sub(start.elapsed());
                continue;
            }
            if let Some(i) = self.reader() {
                self.advance(i)?;
                owed = start.elapsed();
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
        windows: 0,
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
    result
}
