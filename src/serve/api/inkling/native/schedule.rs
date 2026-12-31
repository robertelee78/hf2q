//! One worker, no synthetic batch wait. The scheduler counts only committed
//! tokens. A prompt piece may yield between the attention and FFN of any visit; a
//! writing step is one short piece.
use super::*;
use crate::inference::models::inkling2_loop::{
    forward::{draft, graph, Row},
    vision,
};
use crate::serve::scheduler::{
    AdmitRequest, InflightBatchedScheduler, Scheduler, SchedulerStep, SlotHandle, SlotId,
};
use mlx_native::MlxBuffer;
use pictures::{Pictures, Step};
use std::{io::Write, task::Poll};

mod cohort;
mod pace;
mod pictures;

// Of a prompt piece, attention, FFN and head count as separate stages even when
// submitted together. The clock limits new work, not GPU completion time.
const STAGES: usize = 24;
const QUANTUM: Duration = Duration::from_millis(20);
// Beside conversations that write, reading gets this many times the time of
// their step: a waiting agent has no text at all yet. A short prompt that
// passes a long one gets as many times that one's last piece.
const READING: u32 = 3;

/// Whether a prompt with `left` tokens to go is read before the oldest one.
fn passes(left: usize, oldest: usize) -> bool {
    2 * left <= oldest
}

type Idle<'a, 'd> = (&'a mut Target<'d>, &'a mut Recovery);

struct Lane<'a, 'd, 'v> {
    idle: Option<Idle<'a, 'd>>,
    active: Option<(Active<'v>, Turn<'a, 'd>)>,
    /// When its last request ended, counted in requests.
    finished: u64,
    masks: decode::MaskWorker,
}

struct Active<'v> {
    handle: SlotHandle,
    job: Job,
    images: Vec<ImageSpan>,
    /// Of the picture that is being read, by its index.
    rows: Option<(usize, MlxBuffer)>,
    decoder: decode::Decode<'v>,
    headers: Vec<HeaderChoice>,
    cached: usize,
    publish: bool,
    pending: bool,
    /// Another conversation wrote since this one came.
    shared: bool,
    next: Option<u32>,
    /// Guessed tokens after `next`.
    draft: Vec<u32>,
    draft_accepted: usize,
    draft_offered: usize,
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
    /// End this request with an error; the other conversations go on.
    fn fail(&mut self, what: &str, error: &anyhow::Error) {
        tracing::error!("{what}: {error:#}");
        self.job.delivery.ui_outcome = "failed";
        let _ = self.job.delivery.tx.try_send(GenerationEvent::Error(format!(
            "{what}: the computation failed and was undone ({error:#}). Please send the request again. If it fails again, the model file or the --glp file may be damaged."
        )));
    }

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
                tracing::error!("Inkling generation failed: {error:#}");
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
        // Before the client can send the next request.
        let answered = [&job.req.prompt[..], &decoder.generated].concat();
        decoder.vocab.tokenizer.learn(&answered, prompt_tokens);
        if self.draft_offered != 0 {
            tracing::info!(
                accepted = self.draft_accepted,
                offered = self.draft_offered,
                "Inkling draft"
            );
        }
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
        if finish_reason == "length" {
            // A cut answer is no boundary to go on from, but its prompt is.
            execution.keep_prompt()?;
        }
        self.publish = matches!(outcome, Sample::Finished) && finish_reason != "length";
        Ok(outcome)
    }
}

struct Owner<'a, 'd, 'v, 'f> {
    scheduler: InflightBatchedScheduler,
    lanes: Vec<Lane<'a, 'd, 'v>>,
    pictures: Option<Pictures>,
    vocab: &'v Vocabulary,
    stopping: &'f AtomicBool,
    trace: &'f mut Option<File>,
    schedule: &'f mut Option<File>,
    round: u64,
    /// What the last prompt piece of the oldest reader took.
    piece: Duration,
    finished: u64,
    /// By the number of conversations in a step.
    paces: [pace::Pace; graph::LANES],
}

struct Service {
    start: Instant,
    before: usize,
    prefill: bool,
    is_image: bool,
    /// The vision tower ran, or had to be waited for.
    vision: bool,
    stages: usize,
    cap: usize,
    /// Conversations in the same window of the writing graph.
    lanes: usize,
    failed: bool,
}

impl Service {
    fn decode(start: Instant, before: usize, lanes: usize) -> Self {
        Self {
            start,
            before,
            prefill: false,
            is_image: false,
            vision: false,
            stages: 0,
            cap: 0,
            lanes,
            failed: false,
        }
    }
}

impl<'a, 'd, 'v, 'f> Owner<'a, 'd, 'v, 'f> {
    fn new(
        owners: &'a mut [(Target<'d>, Recovery)],
        pictures: Option<Pictures>,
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
        scheduler.set_prefill_chunk_tokens(owners[0].0.prefill_rows() as u32);
        let lanes = owners
            .iter_mut()
            .map(|(target, recovery)| Lane {
                idle: Some((target, recovery)),
                active: None,
                finished: 0,
                masks: Default::default(),
            })
            .collect();
        Ok(Self {
            scheduler,
            lanes,
            pictures,
            vocab,
            stopping,
            trace,
            schedule,
            round: 0,
            piece: QUANTUM,
            finished: 0,
            paces: Default::default(),
        })
    }

    fn admit(&mut self, job: Job) -> Result<()> {
        let images = self
            .pictures
            .as_ref()
            .map_or(Vec::new(), |p| p.spans(&job.req.images));
        let preferred_slot = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.idle.as_ref().map(|idle| (i, l.finished, idle)))
            // Cold arrivals shouldn't evict an idle returning conversation
            // while another lane has no reusable state.
            .max_by_key(|(i, finished, (target, recovery))| {
                (
                    recovery.rank_media(target, job.session.as_deref(), &job.req.prompt, &images),
                    std::cmp::Reverse(*finished),
                    std::cmp::Reverse(*i),
                )
            })
            .map(|(i, _, _)| SlotId(i as u32));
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
        let lane = handle.slot_id.0 as usize;
        let idle = self.lanes[lane].idle.take();
        let (target, recovery) = idle.context("Inkling occupied slot")?;
        let others = self.lanes.iter().filter_map(|l| l.idle.as_ref());
        let others: Vec<_> = others.map(|(t, r)| (&**t, &**r)).collect();
        let execution = recovery.resume_media(
            target,
            job.session.as_deref(),
            &job.req.prompt,
            &images,
            &others,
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
        self.lanes[lane].active = Some((
            Active {
                handle,
                decoder: decode::Decode::new(&job.req, self.vocab),
                job,
                images,
                rows: None,
                headers: Vec::new(),
                cached,
                publish: false,
                pending: false,
                shared: false,
                next: None,
                draft: Vec::new(),
                draft_accepted: 0,
                draft_offered: 0,
                prefill: Instant::now(),
                decode: None,
                first: None,
            },
            execution,
        ));
        Ok(())
    }

    /// Whether the next tile of the prompt `a`, with `left` tokens to go, may
    /// be a wide one: only for the oldest prompt, and only while nobody writes
    /// and no prompt waits that would pass it now. That one then waits for the
    /// wide tile that has begun and no other. Work space for one wide tile is
    /// planned. Narrow tiles may use it too, so nobody else may hold it.
    fn wide(&mut self, a: &Active<'_>, left: usize) -> bool {
        let oldest = self.scheduler.prefill_handles_fifo().first() == Some(&a.handle);
        let others = self.lanes.iter_mut().filter_map(|l| l.active.as_mut());
        let mut others = others.map(|(b, execution)| (b, execution.target()));
        oldest
            && !a.shared
            && !others.any(|(b, target)| {
                b.decode.is_some()
                    || target.holds_wide()
                    || !b.job.delivery.cancelled()
                        && passes(b.job.req.prompt.len() - target.position(), left)
            })
    }

    /// The waiting prompts, the one to read now first. They are read one after
    /// the other, so that each answer begins as soon as it can. In every
    /// second round a prompt that needs at most half as much as the oldest one
    /// goes first, so a short follow-up does not wait for a long read.
    /// Cancelled ones come before all: they only free their lane.
    fn reading_order(&mut self) -> (Vec<SlotHandle>, Option<SlotHandle>) {
        let mut order = Vec::new();
        let mut cancelled = Vec::new();
        for handle in self.scheduler.prefill_handles_fifo() {
            let lane = &mut self.lanes[handle.slot_id.0 as usize];
            let Some((a, execution)) = &mut lane.active else {
                continue;
            };
            if a.job.delivery.cancelled() {
                cancelled.push(handle);
            } else {
                let left = a.job.req.prompt.len() - execution.target().position();
                order.push((handle, left));
            }
        }
        let mut passing = None;
        if self.round % 2 == 0 {
            let shortest = (0..order.len()).min_by_key(|&i| order[i].1);
            if let Some(i) = shortest.filter(|&i| passes(order[i].1, order[0].1)) {
                order[..=i].rotate_right(1);
                passing = (i > 0).then_some(order[0].0);
            }
        }
        cancelled.extend(order.into_iter().map(|(handle, _)| handle));
        (cancelled, passing)
    }

    fn prefill(&mut self, handle: SlotHandle, mut cap: usize, end: Instant) -> Result<usize> {
        let start = Instant::now();
        let lane = &mut self.lanes[handle.slot_id.0 as usize];
        let (mut a, mut execution) = lane.active.take().context("missing Inkling lane")?;
        ensure!(
            a.handle == handle && a.decode.is_none(),
            "stale Inkling turn"
        );
        let before = execution.target().position();
        let next = a.images.iter().position(|s| before < s.start + s.tokens);
        let span = next.map(|i| a.images[i]);
        let picture = next.filter(|&i| before >= a.images[i].start);
        let is_image = picture.is_some();
        let mut failed = false;
        let mut vision = false;
        let mut stages = 0;
        let mut ready = !a.job.delivery.cancelled() && !self.stopping.load(Relaxed);
        a.rows.take_if(|(i, _)| Some(*i) != picture);
        if let Some(i) = picture.filter(|_| ready && a.rows.is_none()) {
            ready = false;
            vision = true;
            let pictures = self.pictures.as_mut().context("missing projector")?;
            while stages < cap && Instant::now() < end {
                match pictures.step(handle, &a.job.req.images[i]) {
                    Step::Wait => break,
                    Step::Layer => stages += 1,
                    Step::Rows(rows) => {
                        a.rows = Some((i, rows));
                        stages += 1;
                        break;
                    }
                    Step::Failed(reason) => {
                        a.job.delivery.ui_outcome = "failed";
                        let _ = a.job.delivery.tx.try_send(GenerationEvent::Error(reason));
                        failed = true;
                        break;
                    }
                }
            }
        }
        let row = if !ready {
            Poll::Pending
        } else {
            if !a.pending {
                if let Some((i, rows)) = &a.rows {
                    let s = a.images[*i];
                    if before == s.start {
                        execution.before_image()?;
                    }
                    let offset = (before - s.start) * 2304;
                    execution
                        .target()
                        .begin_image_prefill(&s, &rows.as_slice::<f32>()?[offset..])?;
                } else {
                    // Tile text up to the next soft span; the renderer's END
                    // and subsequent text, never a patch, own the final head.
                    let left = a.job.req.prompt.len() - before;
                    let wide = self.wide(&a, left);
                    let prompt = &a.job.req.prompt;
                    let end = span.map_or(prompt.len(), |s| s.start);
                    execution.before_text(wide, end - before)?;
                    execution
                        .target()
                        .begin_prefill(&prompt[before..end], end == prompt.len())?;
                }
                a.pending = true;
            }
            // Visits are sent ahead of the clock. Those of a wide tile are
            // long, so beside others only a few are sent at a time.
            let others = self.lanes.iter().any(|l| l.active.is_some());
            let few = execution.target().few_stages().filter(|_| others);
            cap = cap.min(few.unwrap_or(cap));
            match execution.target().resume_row(cap, end) {
                Ok(slice) => {
                    stages = slice.stages;
                    slice.result
                }
                Err(error) if execution.target().recovered(&error) => {
                    a.fail("Inkling could not read this prompt", &error);
                    a.pending = false;
                    failed = true;
                    Poll::Pending
                }
                Err(error) => return Err(error),
            }
        };
        self.complete(
            a,
            execution,
            row,
            Service {
                start,
                before,
                prefill: true,
                is_image,
                vision,
                stages,
                cap,
                lanes: 0,
                failed,
            },
        )?;
        Ok(stages)
    }

    fn complete(
        &mut self,
        mut a: Active<'v>,
        mut execution: Turn<'a, 'd>,
        row: Poll<Option<Row>>,
        service: Service,
    ) -> Result<()> {
        let Service {
            start,
            before,
            prefill,
            is_image,
            vision,
            stages,
            cap,
            lanes,
            failed,
        } = service;
        let handle = a.handle;
        let lane = &mut self.lanes[handle.slot_id.0 as usize];
        let mut cancelled = a.job.delivery.cancelled() || self.stopping.load(Relaxed);
        let mut finished = failed;
        a.pending &= row.is_pending();
        if let Poll::Ready(row) = row {
            if cancelled {
                // The whole prompt is read, so the next turn can use it.
                if row.is_some() && a.decode.is_none() {
                    execution.retain(&a.job.req.prompt)?;
                }
            } else {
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
            if !failed {
                execution.keep_prompt()?;
            }
            finished = true;
        }
        if let Some(file) = self.schedule.as_mut() {
            writeln!(
                file,
                "{}",
                json!({"round":self.round,"id":a.job.id,"slot":handle.slot_id.0,"generation":handle.generation,
                "phase":if vision {"vision"} else if prefill {"prefill"} else {"decode"},"before":before,"after":execution.target().position(),"pending":a.pending,
                "image":is_image,"lanes":lanes,"mask_start_end_applied_s":a.decoder.take_mask_interval(),
                "stages":stages,"cap":cap,"elapsed_ns":start.elapsed().as_nanos(),"job_ns":a.job.delivery.start.elapsed().as_nanos(),
                "cancelled":cancelled,"finished":finished,"generated":a.decoder.generated.len(),"cached":a.cached})
            )?;
        }
        if finished {
            let (target, recovery) =
                execution.settle(a.publish.then_some(a.decoder.generated.as_slice()))?;
            lane.idle = Some((target, recovery));
            // Also a cancelled or cut answer: its conversation goes on.
            self.finished += 1;
            lane.finished = self.finished;
            if let Some(pictures) = &mut self.pictures {
                pictures.cancel(handle);
            }
            self.scheduler.release(handle);
        } else {
            lane.active = Some((a, execution));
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
            recovery.defer_persistence();
            if let Some(archive) = &archive {
                recovery.attach(archive.clone());
            }
            Ok((target, recovery))
        })
        .collect::<Result<Vec<_>>>()?;
    if let (Some(archive), Some((_, recovery))) = (&archive, owners.first()) {
        archive.conversations(recovery, |ids| vocab.tokenizer.learn(ids, 0));
    }
    let owner = Owner::new(
        &mut owners,
        tower.into().map(Pictures::new),
        jobs.max_capacity(),
        vocab,
        stopping,
        trace,
        schedule,
    )?;
    drive(owner, jobs)?;
    // Dropping the scheduler releases every Turn before clean shutdown
    // persistence. A failed worker must not publish potentially unsettled rows.
    owners
        .iter_mut()
        .try_for_each(|(target, recovery)| recovery.flush(target).map(|_| ()))
}

fn drive(mut owner: Owner<'_, '_, '_, '_>, jobs: &mut mpsc::Receiver<Job>) -> Result<()> {
    let slots = owner.lanes.len();
    loop {
        let active = owner.lanes.iter().filter(|l| l.active.is_some()).count();
        for n in active..slots {
            let job = if n == 0 {
                match jobs.try_recv() {
                    Ok(job) => Some(job),
                    Err(mpsc::error::TryRecvError::Empty) => {
                        // No active lane or queued arrival. Stop
                        // between lanes if an arrival appears during a write.
                        for lane in &mut owner.lanes {
                            if !jobs.is_empty() {
                                break;
                            }
                            if let Some((target, recovery)) = &mut lane.idle {
                                recovery.flush_while(target, || jobs.is_empty())?;
                            }
                        }
                        jobs.blocking_recv()
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => None,
                }
            } else {
                jobs.try_recv().ok()
            };
            let Some(job) = job else {
                if n == 0 {
                    return owner.pictures.map_or(Ok(()), |p| p.tower.settle());
                }
                break;
            };
            if job.delivery.cancelled() || owner.stopping.load(Relaxed) {
                job.delivery.cancel();
            } else if job.req.images.is_empty() || owner.pictures.is_some() {
                owner.admit(job)?;
            } else {
                let _ = job.delivery.tx.try_send(GenerationEvent::Error(
                    "Inkling image input unavailable: no projector loaded".into(),
                ));
            }
        }
        let step = owner
            .scheduler
            .step()
            .map_err(|e| anyhow::anyhow!("Inkling schedule failed: {e:?}"))?;
        let (decoders, reading) = match step {
            SchedulerStep::Idle => continue,
            SchedulerStep::Prefill { .. } => (Vec::new(), true),
            SchedulerStep::Decode { handles } => (handles, false),
            SchedulerStep::Mixed { decode_handles, .. } => (decode_handles, true),
        };
        owner.round += 1;
        if !decoders.is_empty() {
            for (a, _) in owner.lanes.iter_mut().filter_map(|l| l.active.as_mut()) {
                a.shared = true;
            }
        }
        let start = Instant::now();
        owner.decode(&decoders)?;
        if reading {
            let writing = !decoders.is_empty();
            let (order, passing) = owner.reading_order();
            let wrote = start.elapsed();
            let mut read = 0;
            for handle in order {
                let passes = passing == Some(handle);
                let time = match (writing, passes) {
                    (true, _) => READING * wrote,
                    (false, true) => READING * owner.piece.max(QUANTUM),
                    (false, false) => QUANTUM,
                };
                let stages = if passes { 4 * STAGES } else { STAGES };
                let start = Instant::now();
                read = owner.prefill(handle, stages, start + time)?;
                // Without a stage it was cancelled or waits for a picture.
                if read != 0 {
                    if !passes {
                        owner.piece = start.elapsed();
                    }
                    break;
                }
            }
            if read == 0 && !writing {
                // Only a picture file that is being decoded.
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}
