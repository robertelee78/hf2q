//! One thread owns the graph and every slot. A slot's window publications
//! are private until its decoder emits Done. Failed turns cannot be resumed.
use super::{
    slot::Slot,
    turn::Turn,
    vision::{Features, Vision},
    worker, GenerationEvent, Job,
};
use crate::{
    core::qwen4_encoding::VOCAB,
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
    owner: Option<[u8; 32]>,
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
                self.owner = Some(namespace);
                self.turn = Some(turn);
            }
            Err(error) => {
                tracing::error!(%error, "Qwen4 slot admission refused");
                self.slot.finish(false)?;
                self.owner = None;
                turn.end(None);
            }
        }
        Ok(())
    }

    fn finish(&mut self, event: Option<GenerationEvent>, trace: &mut Option<File>) -> Result<()> {
        let turn = self.turn.take().context("idle Qwen4 finish")?;
        let commit = event.is_some() && !turn.cancelled();
        self.slot.finish(commit)?;
        if !commit {
            self.owner = None;
        }
        self.last = Some(Instant::now());
        if let Some(log) = trace {
            writeln!(
                log,
                "{}",
                json!({"event":"finish","id":turn.id,"commit":commit})
            )?;
        }
        turn.end(if commit { event } else { None });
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
        let mut lanes = Vec::with_capacity(self.seats.len());
        for (i, seat) in self.seats.iter_mut().enumerate() {
            if grants[i] == 0 {
                continue;
            }
            if let Err(error) = seat.prepare(grants[i], self.vision) {
                tracing::error!(%error, "Qwen4 lane preparation failed");
                seat.finish(None, &mut self.trace)?;
                continue;
            }
            lanes.push((
                i,
                forward::Lane {
                    slot: seat.slot.cache()?,
                    window: forward::Window {
                        tokens: &seat.tokens,
                        media: seat.features.window(),
                        pending_limit: self.pending,
                        cancel: self.shutdown,
                    },
                },
            ));
        }
        if lanes.is_empty() {
            return Ok(());
        }
        lanes.sort_unstable_by_key(|(i, _)| (demand[*i] != Demand::Decode, *i));
        let mut order = [0; 4];
        let order = &mut order[..lanes.len()];
        let mut windows: Vec<_> = lanes
            .into_iter()
            .zip(order.iter_mut())
            .map(|((i, lane), dest)| {
                *dest = i;
                lane
            })
            .collect();
        let mut out = self.graph.joint(&mut windows, self.table, self.shutdown)?;
        drop(windows);
        if let Some(log) = &mut self.trace {
            let lanes = order.iter().map(|&i| {
                let seat = &self.seats[i];
                let turn = seat.turn.as_ref().expect("participating turn");
                json!({"id":turn.id,"slot":i,"start":seat.cursor,"count":grants[i],"cached":turn.cached,
                       "phase":if demand[i]==Demand::Decode {"decode"} else {"prefill"}})
            }).collect::<Vec<_>>();
            writeln!(
                log,
                "{}",
                json!({"event":"step","lanes":lanes,"width":out.width})
            )?;
        }
        for (&i, row) in order
            .iter()
            .zip(out.logits.chunks_exact_mut(VOCAB as usize))
        {
            let seat = &mut self.seats[i];
            seat.cursor += grants[i];
            let turn = seat.turn.as_mut().context("missing Qwen4 participant")?;
            if turn.cancelled() {
                seat.finish(None, &mut self.trace)?;
                continue;
            }
            if seat.cursor < turn.decoder.req.prompt.len() {
                continue;
            }
            match turn.consume(row) {
                Ok(None) => (),
                Ok(done) => seat.finish(done, &mut self.trace)?,
                Err(error) => {
                    tracing::warn!(%error, "Qwen4 lane aborted");
                    seat.finish(None, &mut self.trace)?;
                }
            }
        }
        Ok(())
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
                let seat = self
                    .seats
                    .iter_mut()
                    .filter(|s| s.turn.is_none())
                    .min_by_key(|s| (s.owner != Some(job.namespace), s.owner.is_some(), s.last))
                    .context("Qwen4 vacancy disappeared")?;
                seat.accept(job, device, runtime)?;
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
            owner: None,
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
