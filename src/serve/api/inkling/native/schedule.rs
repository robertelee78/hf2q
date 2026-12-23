//! One worker, no synthetic batch wait. The scheduler counts only committed
//! tokens. The device may yield between the attention and FFN of any visit.
use super::*;
use crate::inference::models::inkling2_loop::{
    forward::{joint, Row},
    vision,
};
use crate::serve::scheduler::{
    AdmitRequest, InflightBatchedScheduler, Scheduler, SchedulerStep, SlotHandle, SlotId,
};
use std::{io::Write, task::Poll};

mod cohort;
mod projection;

// Attention, FFN and head count as separate stages even when submitted
// together. The clock limits new work, not GPU completion time.
const STAGES: usize = 24;
const QUANTUM: Duration = Duration::from_millis(20);

type Idle<'a, 'd> = (&'a mut Target<'d>, &'a mut Recovery);

struct Lane<'a, 'd, 'v> {
    idle: Option<Idle<'a, 'd>>,
    active: Option<(Active<'v>, Turn<'a, 'd>)>,
    retained: Option<(String, Vec<ProjectedSpan>)>,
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
        &mut self,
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
            self.ui_outcome = "completed";
            Sample::Finished
        } else {
            Sample::Cancelled
        })
    }
}

impl Active<'_> {
    fn sample(
        &mut self,
        execution: &mut Turn<'_, '_>,
        mut row: Row,
        trace: &mut Option<File>,
    ) -> Result<Sample> {
        let job = &mut self.job;
        let decoder = &mut self.decoder;
        let prompt_tokens = job.req.prompt.len();
        if self.decode.is_none() {
            execution.retain(&job.req.prompt)?;
            if job.req.budget == 0 && job.req.sampling.max_tokens >= 8 {
                execution.retain_prompt_undo()?;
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
                job.delivery.ui_outcome = "failed";
                let _ = job.delivery.tx.try_send(GenerationEvent::Error(
                    "invalid Inkling generation or stalled receiver".into(),
                ));
                return Ok(Sample::Finished);
            }
        };
        if let Some(ui) = &job.delivery.ui {
            ui.decode(
                decoder.generated.len(),
                job.req.sampling.max_tokens,
                decoder.generated.len() as f64 / decode.elapsed().as_secs_f64(),
            );
        }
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
                execution.retain_cue(job.req.sampling.max_tokens)?;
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
            recovery: Some(execution.receipt()),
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
                retained: None,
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

    fn admit(&mut self, job: Job) -> Result<()> {
        let preferred_slot = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.idle.as_ref().map(|idle| (i, idle)))
            // Cold arrivals shouldn't evict an idle returning conversation
            // while another lane has no reusable state.
            .max_by_key(|(_, (target, recovery))| {
                recovery.rank_media(
                    target,
                    job.session.as_deref(),
                    &job.req.prompt,
                    &job.projected,
                )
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
        let execution = recovery.resume_media(
            target,
            job.session.as_deref(),
            &job.req.prompt,
            &job.projected,
        )?;
        let cached = execution.cached();
        if let Some(ui) = &job.delivery.ui {
            ui.assign_slot(handle.slot_id.0);
            ui.plan(cached, job.req.prompt.len() - cached);
        }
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
            recovery: Some(execution.receipt()),
        }
        .record(self.trace)?;
        let prefill = if job.projected.is_empty() {
            Instant::now()
        } else {
            job.delivery.start
        };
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
                prefill,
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
        let before = execution.target().position();
        let span = prefill
            .then(|| {
                a.job
                    .projected
                    .iter()
                    .find(|s| before < s.start + s.rows.len() / 2304)
            })
            .flatten();
        let is_image = span.is_some_and(|s| before >= s.start);
        let (stages, row) = if a.job.delivery.cancelled() || self.stopping.load(Relaxed) {
            (0, Poll::Pending)
        } else {
            if !a.pending {
                if let Some(s) = span.filter(|s| before >= s.start) {
                    if before == s.start {
                        execution.before_image()?;
                    }
                    let offset = (before - s.start) * 2304;
                    execution.target().begin_image_prefill(&s.rows[offset..])?;
                } else if prefill {
                    // Tile text up to the next soft span; the renderer's END
                    // and subsequent text, never a patch, own the final head.
                    let prompt = &a.job.req.prompt;
                    let end = span.map_or(prompt.len(), |s| s.start);
                    execution
                        .target()
                        .begin_prefill(&prompt[before..end], end == prompt.len())?;
                } else {
                    let token = a.next.take().context("missing feedback token")?;
                    execution.target().begin_row(token, true)?;
                }
                a.pending = true;
            }
            let slice = execution.target().resume_row(cap, end)?;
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
        mut execution: Turn<'a, 'd>,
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
                    if let Some(ui) = &a.job.delivery.ui {
                        let processed = execution.target().position() - a.cached;
                        ui.prefill(
                            processed,
                            a.job.req.prompt.len() - a.cached,
                            processed as f64 / a.prefill.elapsed().as_secs_f64(),
                        );
                    }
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
        if tracing::enabled!(tracing::Level::DEBUG) {
            #[derive(serde::Serialize)]
            struct Record<'a> {
                kind: &'static str,
                id: &'a str,
                round: u64,
                slot: u32,
                generation: u64,
                phase: &'static str,
                before: usize,
                after: usize,
                pending: bool,
                cancelled: bool,
                finished: bool,
                generated: usize,
                cached: usize,
                stages: usize,
                cap: usize,
                joint: Option<(&'a joint::Width, usize)>,
            }
            let record = Record {
                kind: "service",
                id: &a.job.id,
                round: self.round,
                slot: handle.slot_id.0,
                generation: handle.generation,
                phase: if prefill { "prefill" } else { "decode" },
                before,
                after: execution.target().position(),
                pending: a.pending,
                cancelled,
                finished,
                generated: a.decoder.generated.len(),
                cached: a.cached,
                stages,
                cap,
                joint,
            };
            tracing::debug!(inkling_record = %serde_json::to_string(&record)?, "Inkling execution");
        }
        if finished {
            let (target, recovery) =
                execution.settle(a.publish.then_some(a.decoder.generated.as_slice()))?;
            if tracing::enabled!(tracing::Level::DEBUG) {
                #[derive(serde::Serialize)]
                struct Record<'a> {
                    kind: &'static str,
                    id: &'a str,
                    slot: u32,
                    generation: u64,
                    published: bool,
                    cursor: usize,
                    retained_cursor: Option<usize>,
                }
                let record = Record {
                    kind: "commit",
                    id: &a.job.id,
                    slot: handle.slot_id.0,
                    generation: handle.generation,
                    published: a.publish,
                    cursor: target.position(),
                    retained_cursor: recovery.retained_cursor(target),
                };
                tracing::debug!(inkling_record = %serde_json::to_string(&record)?, "Inkling execution");
            }
            lane.idle = Some((target, recovery));
            if a.publish {
                lane.retained = a
                    .job
                    .session
                    .filter(|_| !a.job.projected.is_empty())
                    .map(|session| (session, a.job.projected));
            }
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
    tower: impl Into<Option<vision::Tower>>,
    archive: Option<Archive>,
    jobs: &mut mpsc::Receiver<Job>,
    vocab: &Vocabulary,
    stopping: &AtomicBool,
    trace: &mut Option<File>,
    schedule: &mut Option<File>,
) -> Result<()> {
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
    let owner = Owner::new(
        &mut owners,
        jobs.max_capacity(),
        vocab,
        stopping,
        trace,
        schedule,
    )?;
    drive(owner, tower.into(), jobs)
}

fn drive(
    mut owner: Owner<'_, '_, '_, '_>,
    mut tower: Option<vision::Tower>,
    jobs: &mut mpsc::Receiver<Job>,
) -> Result<()> {
    let slots = owner.lanes.len();
    let mut next_decode = 0;
    let mut owed_prefill = false;
    let mut projection = projection::Queue::default();
    loop {
        projection.reap_waiters(owner.stopping.load(Relaxed));
        let active = owner.lanes.iter().filter(|l| l.active.is_some()).count();
        for n in active + projection.len()..slots {
            let job = if n == 0 {
                jobs.blocking_recv()
            } else {
                jobs.try_recv().ok()
            };
            let Some(job) = job else {
                if n == 0 {
                    return tower.map_or(Ok(()), vision::Tower::settle);
                }
                break;
            };
            if job.delivery.cancelled() || owner.stopping.load(Relaxed) {
                job.delivery.cancel();
            } else if job.req.images.is_empty() {
                owner.admit(job)?;
            } else if tower.is_some() {
                projection.enqueue(job)?;
            } else {
                let _ = job.delivery.tx.try_send(GenerationEvent::Error(
                    "Inkling image input unavailable: no projector loaded".into(),
                ));
            }
        }
        // A projection owns at most one layer before returning to ready
        // streams. Do not block on arrivals while a projection is pending.
        if projection.len() != 0 {
            projection.step(
                tower.as_mut().context("missing admitted projector")?,
                &mut owner,
            )?;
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
