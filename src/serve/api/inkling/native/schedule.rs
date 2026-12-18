//! One worker, no synthetic batch wait. The scheduler counts only committed
//! tokens. The device may yield between the attention and FFN of any visit.
use super::*;
use crate::inference::models::inkling2_loop::forward::{joint, Row};
use crate::serve::scheduler::{
    AdmitRequest, InflightBatchedScheduler, Scheduler, SchedulerStep, SlotHandle, SlotId,
};
use std::{io::Write, task::Poll};

mod cohort;

// Attention, FFN and head count as separate stages even when submitted
// together. The clock limits new work, not GPU completion time.
const STAGES: usize = 24;
const QUANTUM: Duration = Duration::from_millis(20);

type Idle<'a, 'd> = (&'a mut Target<'d>, &'a mut Recovery);

enum Execution<'a, 'd> {
    Text(Turn<'a, 'd>),
    Image(Idle<'a, 'd>),
}

impl<'a, 'd> Execution<'a, 'd> {
    fn target(&mut self) -> &mut Target<'d> {
        match self {
            Self::Text(turn) => turn.target(),
            Self::Image((target, _)) => target,
        }
    }

    fn receipt(&self) -> Option<Receipt> {
        match self {
            Self::Text(turn) => Some(turn.receipt()),
            Self::Image(_) => None,
        }
    }
}

struct Lane<'a, 'd, 'v> {
    idle: Option<Idle<'a, 'd>>,
    active: Option<(Active<'v>, Execution<'a, 'd>)>,
    masks: decode::MaskWorker,
}

struct Active<'v> {
    handle: SlotHandle,
    job: Job,
    decoder: decode::Decode<'v>,
    headers: Vec<HeaderChoice>,
    cached: usize,
    publish: bool,
    pending: bool,
    next: Option<u32>,
    prefill: Instant,
    decode: Option<Instant>,
    first: Option<f64>,
}

enum Sample {
    Continue,
    Finished,
    Cancelled,
}

impl Delivery {
    fn finish_sample(
        &self,
        record: TokenRecord<'_>,
        trace: &mut Option<File>,
        done: GenerationEvent,
    ) -> Result<Sample> {
        // Decide once, after sampling. Never reverse a terminal decision if
        // the deadline crosses while the trace is being written.
        if self.cancelled() {
            return Ok(Sample::Cancelled);
        }
        record.record(trace)?;
        Ok(if self.tx.try_send(done).is_ok() {
            Sample::Finished
        } else {
            Sample::Cancelled
        })
    }
}

impl Active<'_> {
    fn sample(
        &mut self,
        execution: &mut Execution<'_, '_>,
        mut row: Row,
        trace: &mut Option<File>,
    ) -> Result<Sample> {
        let job = &mut self.job;
        let decoder = &mut self.decoder;
        let prompt_tokens = job.req.prompt.len();
        if self.decode.is_none() {
            if let Execution::Text(turn) = execution {
                turn.retain(&job.req.prompt)?;
            }
            self.decode = Some(Instant::now());
        }
        let decode = self.decode.unwrap();
        let header = (trace.is_some()
            && decoder.generated.last() == Some(&crate::core::inkling_encoding::ASSISTANT))
        .then(|| (decoder.generated.len(), row.greedy()));
        decoder.wait_mask()?;
        if job.delivery.cancelled() {
            return Ok(Sample::Cancelled);
        }
        let step = decoder.step(&mut job.req, &mut row.logits, |event| {
            self.first
                .get_or_insert_with(|| job.delivery.start.elapsed().as_secs_f64() * 1000.);
            job.delivery.delta(event)
        });
        if job.delivery.cancelled() {
            return Ok(Sample::Cancelled);
        }
        let (next, finish) = match step {
            Ok(result) => result,
            Err(error) => {
                eprintln!("Inkling generation failed: {error:#}");
                let _ = job.delivery.tx.try_send(GenerationEvent::Error(
                    "invalid Inkling generation or stalled receiver".into(),
                ));
                return Ok(Sample::Finished);
            }
        };
        if let Some((offset, raw_top)) = header {
            self.headers.push(HeaderChoice {
                offset,
                raw_top,
                allowed: row
                    .logits
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, s)| s.is_finite())
                    .collect(),
            });
        }
        let Some(finish_reason) = finish else {
            // At zero budget the only legal next token after THINK is END.
            // Preserve the last boundary the history renderer can echo.
            if next == crate::core::inkling_encoding::THINK && job.req.budget == 0 {
                if let Execution::Text(turn) = execution {
                    turn.retain_cue(job.req.sampling.max_tokens)?;
                }
            }
            self.next = Some(next);
            return Ok(Sample::Continue);
        };
        let record = TokenRecord {
            id: &job.id,
            stage: finish_reason,
            ids: &decoder.generated,
            cached: self.cached,
            terminal: Some(next),
            headers: &self.headers,
            recovery: execution.receipt(),
        };
        let done = GenerationEvent::Done {
            finish_reason,
            prompt_tokens,
            completion_tokens: decoder.generated.len(),
            stats: StreamStats {
                cached_prompt_tokens: Some(self.cached),
                reasoning_tokens: Some(decoder.reasoning),
                time_to_first_token_ms: self.first,
                prefill_time_secs: Some((decode - self.prefill).as_secs_f64()),
                decode_time_secs: Some(decode.elapsed().as_secs_f64()),
                total_time_secs: Some(job.delivery.start.elapsed().as_secs_f64()),
                ..Default::default()
            },
        };
        let outcome = job.delivery.finish_sample(record, trace, done)?;
        self.publish = matches!(outcome, Sample::Finished) && finish_reason != "length";
        Ok(outcome)
    }
}

struct Owner<'a, 'd, 'v, 'f> {
    scheduler: InflightBatchedScheduler,
    lanes: Vec<Lane<'a, 'd, 'v>>,
    vocab: &'v Vocabulary,
    stopping: &'f AtomicBool,
    trace: &'f mut Option<File>,
    schedule: &'f mut Option<File>,
    round: u64,
}

struct Service<'w> {
    start: Instant,
    before: usize,
    prefill: bool,
    is_image: bool,
    stages: usize,
    cap: usize,
    joint: Option<(&'w joint::Width, usize)>,
}

impl<'a, 'd, 'v, 'f> Owner<'a, 'd, 'v, 'f> {
    fn new(
        owners: &'a mut [(Target<'d>, Recovery)],
        capacity: usize,
        vocab: &'v Vocabulary,
        stopping: &'f AtomicBool,
        trace: &'f mut Option<File>,
        schedule: &'f mut Option<File>,
    ) -> Result<Self> {
        let budget = owners[0]
            .0
            .admission()
            .context("missing Inkling reservation")?
            .plan
            .fixed_kv_budget()?;
        let slots = owners.len();
        let mut scheduler = InflightBatchedScheduler::new_with_kv_budget_and_floor(
            capacity as u32,
            slots as u32,
            budget,
            budget / slots as u64,
        );
        scheduler.set_prefill_chunk_tokens(Target::PREFILL_ROWS as u32);
        let lanes = owners
            .iter_mut()
            .map(|(target, recovery)| Lane {
                idle: Some((target, recovery)),
                active: None,
                masks: Default::default(),
            })
            .collect();
        Ok(Self {
            scheduler,
            lanes,
            vocab,
            stopping,
            trace,
            schedule,
            round: 0,
        })
    }

    // Only typed, already projected graph jobs may carry a soft span.
    fn admit(&mut self, job: Job) -> Result<()> {
        if let Some(span) = &job.image {
            let count = span.rows.len() / 2304;
            let end = span
                .start
                .checked_add(count)
                .context("image span overflow")?;
            ensure!(
                job.session.is_none()
                    && count != 0
                    && span.rows.len() % 2304 == 0
                    && span.start > 0
                    && end < job.req.prompt.len()
                    && job.req.prompt[span.start - 1] == 200005
                    && job.req.prompt[end] == 200010
                    && job.req.prompt[span.start..end]
                        .iter()
                        .all(|&id| id == 200054),
                "unbound Inkling graph image"
            );
        }
        let preferred_slot = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.idle.as_ref().map(|idle| (i, idle)))
            // Cold arrivals shouldn't evict an idle returning conversation
            // while another lane has no reusable state.
            .max_by_key(|(_, (target, recovery))| {
                recovery.rank(target, job.session.as_deref(), &job.req.prompt)
            })
            .map(|(i, _)| SlotId(i as u32));
        let slot = self
            .scheduler
            .admit(AdmitRequest {
                prompt_tokens: job.req.prompt.len().try_into()?,
                max_tokens: job.req.sampling.max_tokens.try_into()?,
                preferred_slot,
                ..Default::default()
            })
            .map_err(|e| anyhow::anyhow!("Inkling admission failed: {e:?}"))?;
        let handle = slot.handle.context("no free Inkling slot")?;
        let lane = &mut self.lanes[handle.slot_id.0 as usize];
        let (target, recovery) = lane.idle.take().context("Inkling occupied slot")?;
        let execution = if let Some(span) = &job.image {
            ensure!(
                span.identity == target.identity(),
                "wrong Inkling image identity"
            );
            recovery.displace(target)?;
            Execution::Image((target, recovery))
        } else {
            Execution::Text(recovery.resume(target, job.session.as_deref(), &job.req.prompt)?)
        };
        let cached = execution.receipt().map_or(0, |r| r.cached);
        if cached != 0 {
            self.scheduler
                .advance_after_prefill(handle, cached.try_into()?);
        }
        TokenRecord {
            id: &job.id,
            stage: "prompt",
            ids: &job.req.prompt,
            cached,
            terminal: None,
            headers: &[],
            recovery: execution.receipt(),
        }
        .record(self.trace)?;
        lane.active = Some((
            Active {
                handle,
                decoder: decode::Decode::new(&job.req, self.vocab),
                job,
                headers: Vec::new(),
                cached,
                publish: false,
                pending: false,
                next: None,
                prefill: Instant::now(),
                decode: None,
                first: None,
            },
            execution,
        ));
        Ok(())
    }

    fn service(
        &mut self,
        handle: SlotHandle,
        prefill: bool,
        cap: usize,
        end: Instant,
    ) -> Result<usize> {
        let start = Instant::now();
        let lane = &mut self.lanes[handle.slot_id.0 as usize];
        let (mut a, mut execution) = lane.active.take().context("missing Inkling lane")?;
        ensure!(
            a.handle == handle && a.decode.is_none() == prefill,
            "stale Inkling turn"
        );
        let target = execution.target();
        let before = target.position();
        let image = a.job.image.as_ref().and_then(|span| {
            let row = before.checked_sub(span.start)?;
            span.rows.get(row * 2304..(row + 1) * 2304)
        });
        let is_image = image.is_some();
        let (stages, row) = if a.job.delivery.cancelled() || self.stopping.load(Relaxed) {
            (0, Poll::Pending)
        } else {
            if !a.pending {
                if let Some(row) = image {
                    // Admission guarantees a text suffix after the image.
                    target.begin_image_row(row, false)?;
                } else if prefill {
                    // Tile text on either side of the image, but never embed a
                    // projected placeholder or sample at the prefix boundary.
                    let prompt = &a.job.req.prompt;
                    let end = a
                        .job
                        .image
                        .as_ref()
                        .filter(|s| before < s.start)
                        .map_or(prompt.len(), |s| s.start);
                    target.begin_prefill(&prompt[before..end], end == prompt.len())?;
                } else {
                    let token = a.next.take().context("missing feedback token")?;
                    target.begin_row(token, true)?;
                }
                a.pending = true;
            }
            let slice = target.resume_row(cap, end)?;
            (slice.stages, slice.result)
        };
        self.complete(
            a,
            execution,
            row,
            Service {
                start,
                before,
                prefill,
                is_image,
                stages,
                cap,
                joint: None,
            },
        )?;
        Ok(stages)
    }

    fn complete(
        &mut self,
        mut a: Active<'v>,
        mut execution: Execution<'a, 'd>,
        row: Poll<Option<Row>>,
        service: Service<'_>,
    ) -> Result<()> {
        let Service {
            start,
            before,
            prefill,
            is_image,
            stages,
            cap,
            joint,
        } = service;
        let handle = a.handle;
        let lane = &mut self.lanes[handle.slot_id.0 as usize];
        let mut cancelled = a.job.delivery.cancelled() || self.stopping.load(Relaxed);
        let mut finished = false;
        a.pending &= row.is_pending();
        if let Poll::Ready(row) = row {
            if !cancelled {
                if prefill {
                    let committed = execution.target().position() - before;
                    self.scheduler
                        .advance_after_prefill(handle, committed.try_into()?);
                }
                if let Some(row) = row {
                    match a.sample(&mut execution, row, self.trace)? {
                        Sample::Continue => {
                            a.decoder.prepare_mask(
                                &a.job.req,
                                &mut lane.masks,
                                self.schedule.is_some(),
                            )?;
                            self.scheduler.advance_after_decode(handle)
                        }
                        Sample::Finished => finished = true,
                        Sample::Cancelled => cancelled = true,
                    }
                }
            }
        }
        if cancelled {
            a.job.delivery.cancel();
            if a.pending {
                execution.target().cancel_row()?;
            }
            finished = true;
        }
        if let Some(file) = self.schedule.as_mut() {
            writeln!(
                file,
                "{}",
                json!({"round":self.round,"id":a.job.id,"slot":handle.slot_id.0,"generation":handle.generation,
                "phase":if prefill {"prefill"} else {"decode"},"before":before,"after":execution.target().position(),"pending":a.pending,
                "image":is_image,"joint":joint,"mask_start_end_applied_s":a.decoder.take_mask_interval(),
                "stages":stages,"cap":cap,"elapsed_ns":start.elapsed().as_nanos(),"job_ns":a.job.delivery.start.elapsed().as_nanos(),
                "cancelled":cancelled,"finished":finished,"generated":a.decoder.generated.len(),"cached":a.cached})
            )?;
        }
        if finished {
            lane.idle = Some(match execution {
                Execution::Text(turn) => {
                    turn.settle(a.publish.then_some(a.decoder.generated.as_slice()))?
                }
                Execution::Image(idle) => idle,
            });
            self.scheduler.release(handle);
        } else {
            lane.active = Some((a, execution));
            if prefill {
                self.scheduler.yield_prefill_turn(handle);
            }
        }
        Ok(())
    }
}

pub(super) fn run(
    targets: Vec<Target<'_>>,
    archive: Option<Archive>,
    jobs: &mut mpsc::Receiver<Job>,
    vocab: &Vocabulary,
    stopping: &AtomicBool,
    trace: &mut Option<File>,
    schedule: &mut Option<File>,
) -> Result<()> {
    let slots = targets.len();
    let mut owners = targets
        .into_iter()
        .map(|target| {
            let mut recovery = Recovery::new(&target)?;
            if let Some(archive) = &archive {
                recovery.attach(archive.clone());
            }
            Ok((target, recovery))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut owner = Owner::new(
        &mut owners,
        jobs.max_capacity(),
        vocab,
        stopping,
        trace,
        schedule,
    )?;
    let mut next_decode = 0;
    let mut owed_prefill = false;
    loop {
        let active = owner.lanes.iter().filter(|l| l.active.is_some()).count();
        for n in active..slots {
            let job = if n == 0 {
                jobs.blocking_recv()
            } else {
                jobs.try_recv().ok()
            };
            let Some(job) = job else {
                if n == 0 {
                    return Ok(());
                }
                break;
            };
            if job.delivery.cancelled() || stopping.load(Relaxed) {
                job.delivery.cancel();
            } else {
                owner.admit(job)?;
            }
        }
        let step = owner
            .scheduler
            .step()
            .map_err(|e| anyhow::anyhow!("Inkling schedule failed: {e:?}"))?;
        let (mut decoders, prefill) = match step {
            SchedulerStep::Idle => continue,
            SchedulerStep::Prefill { handle, n_tokens } => (Vec::new(), Some((handle, n_tokens))),
            SchedulerStep::Decode { handles } => (handles, None),
            SchedulerStep::Mixed {
                prefill,
                n_prefill_tokens,
                decode_handles,
            } => (decode_handles, Some((prefill, n_prefill_tokens))),
        };
        owner.round += 1;
        let start = Instant::now();
        let end = start + QUANTUM;
        let mut left = STAGES;
        let has_decoders = !decoders.is_empty();
        // Finish a deferred prefill slice before starting another Mixed step
        // if one indivisible decode submission exhausted the last deadline.
        if has_decoders && !(owed_prefill && prefill.is_some()) {
            let (reserve, until) = if prefill.is_some() {
                (STAGES / 2, start + QUANTUM / 2)
            } else {
                (0, end)
            };
            left -= owner.decode(&mut decoders, &mut next_decode, left - reserve, until)?;
        }
        owed_prefill = false;
        if let Some(first) = prefill {
            let fifo = owner.scheduler.prefill_quanta_fifo();
            ensure!(fifo.first() == Some(&first), "Inkling prefill order drift");
            let width = fifo.len();
            owed_prefill = true;
            for (h, _) in fifo {
                if Instant::now() >= end {
                    break;
                }
                // A joined decode cohort can use only one visit per turn.
                // Don't spend its unused credit on a wide prompt before
                // returning to the streams that are already generating.
                let cap = if width > 1 {
                    1
                } else if has_decoders {
                    left.min(2)
                } else {
                    left
                };
                let used = owner.service(h, true, cap, end)?;
                left -= used;
                if used > 0 {
                    owed_prefill = false;
                }
            }
        }
    }
}

#[cfg(test)]
mod proof;
