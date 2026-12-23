//! One thread owns the graph and every slot. A slot's window publications
//! are private until its decoder emits Done. Failed turns cannot be resumed.
use super::{
    slot::Slot,
    turn::Turn,
    vision::{Features, Vision},
    worker, GenerationEvent, Job,
};
use crate::{
    inference::models::qwen4exp::{
        cache::Token,
        forward::{self, Demand},
        ple,
    },
    serve::qwen4_admission::Runtime,
};
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use serde_json::json;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    sync::{
        atomic::{AtomicBool, Ordering::Acquire},
        mpsc::SyncSender,
    },
    time::Instant,
};
use tokio::sync::mpsc;

struct Seat {
    slot: Slot,
    used: bool,
    last: Option<Instant>,
    turn: Option<Turn>,
    cursor: usize,
    tokens: Vec<Token>,
    features: Features,
}

impl Seat {
    fn accept(&mut self, job: Job, device: &MlxDevice, runtime: &Runtime) -> Result<()> {
        let namespace = job.namespace;
        let Ok(mut turn) = job.begin() else {
            return Ok(());
        };
        if turn.cancelled() {
            turn.end(None);
            return Ok(());
        }
        match self.slot.begin(
            device,
            runtime.source.descriptor(),
            namespace,
            runtime.projector,
            &turn.decoder.req,
        ) {
            Ok(cached) => {
                self.cursor = cached;
                self.features = Features::default();
                turn.cached = cached;
                self.used = true;
                self.turn = Some(turn);
            }
            Err(error) => {
                tracing::error!(%error, "Qwen4 slot admission refused");
                self.slot.finish(false)?;
                self.used = false;
                turn.end(None);
            }
        }
        Ok(())
    }

    fn finish(&mut self, event: Option<GenerationEvent>, trace: &mut Option<File>) -> Result<()> {
        let turn = self.turn.take().context("idle Qwen4 finish")?;
        let cancelled = turn.cancelled();
        let commit = matches!(event, Some(GenerationEvent::Done { .. })) && !cancelled;
        self.slot.finish(commit)?;
        if !commit {
            self.used = false;
        }
        self.last = Some(Instant::now());
        if let Some(log) = trace {
            writeln!(
                log,
                "{}",
                json!({"event":"finish","id":turn.id,"commit":commit})
            )?;
        }
        turn.end(event.filter(|_| !cancelled));
        Ok(())
    }

    fn demand(&self) -> Demand {
        let Some(turn) = &self.turn else {
            return Demand::Idle;
        };
        let prompt = turn.decoder.req.prompt.len();
        if self.cursor < prompt {
            Demand::Prefill(self.slot.prefill_rows(self.cursor, prompt))
        } else {
            Demand::Decode
        }
    }

    fn prepare(&mut self, count: usize, vision: &mut Vision<'_>) -> Result<()> {
        let turn = self.turn.as_ref().context("idle Qwen4 window")?;
        let prompt = &turn.decoder.req.prompt;
        let ids = if self.cursor < prompt.len() {
            self.slot.checkpoint(prompt.len())?;
            &prompt[self.cursor..self.cursor + count]
        } else {
            std::slice::from_ref(
                turn.decoder
                    .generated
                    .last()
                    .context("missing Qwen4 decode token")?,
            )
        };
        worker::tokens(
            &mut self.tokens,
            self.cursor,
            ids,
            &turn.decoder.req.media.spans,
        );
        vision.gather(
            &turn.decoder.req.media,
            self.cursor..self.cursor + count,
            &mut self.features,
        )
    }
}

struct Cohort<'a, 'd> {
    seats: Vec<Seat>,
    graph: &'a mut forward::Graph<'d>,
    table: &'a mut ple::Reader<'d>,
    vision: &'a mut Vision<'d>,
    trace: Option<File>,
    shutdown: &'a AtomicBool,
    pending: usize,
}

impl Cohort<'_, '_> {
    fn step(&mut self) -> Result<()> {
        let mut demand = [Demand::Idle; 4];
        for (i, seat) in self.seats.iter_mut().enumerate() {
            if seat.turn.as_ref().is_some_and(Turn::cancelled) {
                seat.finish(None, &mut self.trace)?;
            }
            demand[i] = seat.demand();
        }
        let grants = forward::allot(&demand, self.table.charge().envelope.tokens)?;
        // One lane after the other, new tokens before prompts: the graph's
        // fast kernels take one sequence, and a shared window is slower.
        let order = |decode| {
            (0..self.seats.len())
                .filter(move |&i| grants[i] != 0 && (demand[i] == Demand::Decode) == decode)
        };
        for i in order(true).chain(order(false)).collect::<Vec<_>>() {
            self.advance(i, grants[i])?;
        }
        Ok(())
    }

    fn advance(&mut self, i: usize, count: usize) -> Result<()> {
        let seat = &mut self.seats[i];
        if let Err(error) = seat.prepare(count, self.vision) {
            tracing::error!(%error, "Qwen4 lane preparation failed");
            return seat.finish(super::request::damaged(&error), &mut self.trace);
        }
        let start = seat.cursor;
        let turn = seat.turn.as_mut().context("missing Qwen4 participant")?;
        let prompt = turn.decoder.req.prompt.len();
        if let Some(log) = &mut self.trace {
            let phase = if start < prompt { "prefill" } else { "decode" };
            writeln!(
                log,
                "{}",
                json!({"event":"step","id":turn.id,"slot":i,"start":start,"count":count,
                       "cached":turn.cached,"phase":phase})
            )?;
        }
        let window = forward::Window {
            tokens: &seat.tokens,
            media: seat.features.window(),
            pending_limit: self.pending,
            cancel: self.shutdown,
        };
        let cache = seat.slot.cache()?;
        seat.cursor += count;
        if seat.cursor < prompt {
            return self.graph.prefix(cache, self.table, window);
        }
        let mut out = self.graph.step(cache, self.table, window)?;
        if turn.cancelled() {
            return seat.finish(None, &mut self.trace);
        }
        match turn.consume(&mut out.logits) {
            Ok(None) => Ok(()),
            Ok(done) => seat.finish(done, &mut self.trace),
            Err(error) => {
                tracing::warn!(%error, "Qwen4 lane aborted");
                seat.finish(None, &mut self.trace)
            }
        }
    }

    fn drive(
        &mut self,
        device: &MlxDevice,
        runtime: &Runtime,
        jobs: &mut mpsc::Receiver<Job>,
    ) -> Result<()> {
        while !self.shutdown.load(Acquire) {
            let vacancies = self.seats.iter().filter(|s| s.turn.is_none()).count();
            for i in 0..vacancies {
                // Never wait for batch fill. If the queue closes, drain the
                // admitted turns before returning the reservation to the pool.
                let job = if i == 0 && vacancies == self.seats.len() {
                    let Some(job) = jobs.blocking_recv() else {
                        return Ok(());
                    };
                    job
                } else {
                    let Ok(job) = jobs.try_recv() else { break };
                    job
                };
                // Clients often name neither user nor session, so only the text
                // tells conversations apart: continue the one this request
                // shares most with, else take an unused slot, else the oldest.
                let mut best = None;
                for (i, seat) in self.seats.iter().enumerate() {
                    if seat.turn.is_some() {
                        continue;
                    }
                    let rows = seat.slot.reusable(
                        runtime.source.descriptor(),
                        job.namespace,
                        runtime.projector,
                        &job.req,
                    );
                    // `accept` reports what is wrong with the request or slot.
                    let rows = rows.unwrap_or(0);
                    let rank = (std::cmp::Reverse(rows), seat.used, seat.last, i);
                    if best.is_none_or(|b| rank < b) {
                        best = Some(rank);
                    }
                }
                let (.., i) = best.context("Qwen4 vacancy disappeared")?;
                self.seats[i].accept(job, device, runtime)?;
            }
            self.step()?;
        }
        Ok(())
    }
}

pub(super) fn run<'d>(
    device: &'d MlxDevice,
    runtime: &'d Runtime,
    shutdown: &AtomicBool,
    graph: &mut forward::Graph<'d>,
    table: &mut ple::Reader<'d>,
    vision: &mut Vision<'d>,
    mut jobs: mpsc::Receiver<Job>,
    ready: SyncSender<u64>,
) -> Result<()> {
    ensure!(
        runtime.slots <= runtime.ple.envelope.boundaries,
        "Qwen4 reader cannot progress all admitted slots"
    );
    let trace = std::env::var_os("HF2Q_QWEN4_SCHEDULE")
        .map(|path| {
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(path)
        })
        .transpose()?;
    let seats = (0..runtime.slots)
        .map(|_| Seat {
            slot: Slot::new(
                runtime.context,
                runtime.committed,
                runtime.anchor,
                runtime.archive.as_ref(),
            ),
            used: false,
            last: None,
            turn: None,
            cursor: 0,
            tokens: Vec::new(),
            features: Features::default(),
        })
        .collect();
    let mut cohort = Cohort {
        seats,
        graph,
        table,
        vision,
        trace,
        shutdown,
        pending: runtime.pending,
    };
    ready.send(runtime.peak).context("Qwen4 launch abandoned")?;
    let result = cohort.drive(device, runtime, &mut jobs);
    // Fail-stop on any shared error. Close admission first, fail every
    // outstanding response and discard this entire device generation.
    jobs.close();
    for seat in &mut cohort.seats {
        if let Some(turn) = seat.turn.take() {
            turn.end(None);
        }
    }
    while let Some(job) = jobs.blocking_recv() {
        if let Ok(turn) = job.begin() {
            turn.end(None);
        }
    }
    if shutdown.load(Acquire) && result.as_ref().is_err_and(|e| e.is::<forward::Cancelled>()) {
        return Ok(());
    }
    result
}
