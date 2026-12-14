//! One worker, no synthetic batch wait. The scheduler counts only committed
//! tokens. The device may yield between the attention and FFN of any visit.
use super::*;
use crate::inference::models::inkling2_loop::forward::Row;
use crate::serve::scheduler::{
    AdmitRequest, InflightBatchedScheduler, Scheduler, SchedulerStep, SlotHandle, SlotId,
};
use std::{io::Write, task::Poll};

// A stage is one attention, FFN or head submission. A submitted stage is
// indivisible: the clock limits new submissions, not GPU completion time.
const STAGES: usize = 24;
const QUANTUM: Duration = Duration::from_millis(20);

struct Lane<'d, 'v> {
    target: Target<'d>,
    retained: Retained,
    active: Option<Active<'v>>,
}

struct Active<'v> {
    handle: SlotHandle,
    job: Job,
    decoder: decode::Decode<'v>,
    headers: Vec<HeaderChoice>,
    cached: usize,
    prompt: Option<Prompt>,
    pending: bool,
    next: Option<u32>,
    prefill: Instant,
    decode: Option<Instant>,
    first: Option<f64>,
}

impl Active<'_> {
    fn sample(
        &mut self,
        target: &Target<'_>,
        mut row: Row,
        trace: &mut Option<File>,
        retained: &mut Retained,
    ) -> Result<bool> {
        let job = &mut self.job;
        let decoder = &mut self.decoder;
        let prompt_tokens = job.req.prompt.len();
        if self.decode.is_none() {
            if job.session.is_some() {
                self.prompt = Some(Prompt {
                    len: prompt_tokens,
                    key: target.prefix_key(),
                    image: target.checkpoint(usize::MAX)?,
                });
            }
            self.decode = Some(Instant::now());
        }
        let decode = self.decode.unwrap();
        let header = (trace.is_some()
            && decoder.generated.last() == Some(&crate::core::inkling_encoding::ASSISTANT))
        .then(|| (decoder.generated.len(), row.greedy()));
        // Never stall the device owner behind another client's socket. A
        // closed or exhausted consumer loses this request, not its peers.
        let send = |event| {
            job.tx
                .try_send(event)
                .map_err(|_| anyhow::anyhow!("client disconnected or stalled"))
        };
        let step = decoder.step(&mut job.req, &mut row.logits, |event| {
            self.first
                .get_or_insert_with(|| job.start.elapsed().as_secs_f64() * 1000.);
            send(event)
        });
        let (next, finish) = match step {
            Ok(result) => result,
            Err(error) => {
                eprintln!("Inkling generation failed: {error:#}");
                let _ = send(GenerationEvent::Error(
                    "invalid Inkling generation or stalled receiver".into(),
                ));
                return Ok(true);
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
            self.next = Some(next);
            return Ok(false);
        };
        TokenRecord {
            id: &job.id,
            stage: finish_reason,
            ids: &decoder.generated,
            cached: self.cached,
            terminal: Some(next),
            headers: &self.headers,
        }
        .record(trace)?;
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
                total_time_secs: Some(job.start.elapsed().as_secs_f64()),
                ..Default::default()
            },
        };
        if send(done).is_ok() && job.session.is_some() && finish_reason != "length" {
            // A sampled terminal not fed to the graph isn't part of the state.
            let processed = target
                .position()
                .checked_sub(prompt_tokens)
                .context("invalid target cursor")?;
            let ids = decoder
                .generated
                .get(..processed)
                .context("invalid generated cursor")?;
            retained.ids = std::mem::take(&mut job.req.prompt);
            retained.ids.extend_from_slice(ids);
            retained.prompt = self.prompt.take();
            retained.session = job.session.take();
        }
        Ok(true)
    }
}

struct Owner<'d, 'v, 'f> {
    scheduler: InflightBatchedScheduler,
    lanes: Vec<Lane<'d, 'v>>,
    vocab: &'v Vocabulary,
    stopping: &'f AtomicBool,
    trace: &'f mut Option<File>,
    schedule: &'f mut Option<File>,
    round: u64,
}

impl Owner<'_, '_, '_> {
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
                    && span.identity == self.lanes[0].target.identity()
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
            .filter(|(_, l)| l.active.is_none())
            // Cold arrivals shouldn't evict an idle returning conversation
            // while another lane has no reusable state.
            .max_by_key(|(_, l)| {
                (
                    l.retained.matching(job.session.as_deref(), &job.req.prompt),
                    l.retained.session.is_none(),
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
        ensure!(lane.active.is_none(), "Inkling occupied slot");
        let cached = std::mem::take(&mut lane.retained).resume(
            &mut lane.target,
            job.session.as_deref(),
            &job.req.prompt,
        )?;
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
        }
        .record(self.trace)?;
        lane.active = Some(Active {
            handle,
            decoder: decode::Decode::new(&job.req, self.vocab),
            job,
            headers: Vec::new(),
            cached,
            prompt: None,
            pending: false,
            next: None,
            prefill: Instant::now(),
            decode: None,
            first: None,
        });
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
        let mut a = lane.active.take().context("missing Inkling lane")?;
        ensure!(
            a.handle == handle && a.decode.is_none() == prefill,
            "stale Inkling turn"
        );
        let target = &mut lane.target;
        let before = target.position();
        let image = a.job.image.as_ref().and_then(|span| {
            let row = before.checked_sub(span.start)?;
            span.rows.get(row * 2304..(row + 1) * 2304)
        });
        let mut stages = 0;
        let mut finished = false;
        let mut cancelled = a.job.tx.is_closed() || self.stopping.load(Relaxed);
        let is_image = image.is_some();
        if !cancelled {
            if !a.pending {
                let token = if prefill {
                    a.job.req.prompt[before]
                } else {
                    a.next.take().context("missing feedback token")?
                };
                let emit = !prefill || before + 1 == a.job.req.prompt.len();
                if let Some(row) = image {
                    target.begin_image_row(row, emit)?;
                } else {
                    target.begin_row(token, emit)?;
                }
                a.pending = true;
            }
            let slice = target.resume_row(cap, end)?;
            stages = slice.stages;
            a.pending = slice.result.is_pending();
            cancelled = a.job.tx.is_closed() || self.stopping.load(Relaxed);
            if !cancelled {
                if let Poll::Ready(row) = slice.result {
                    if prefill {
                        self.scheduler.advance_after_prefill(handle, 1);
                    }
                    if let Some(row) = row {
                        finished = a.sample(target, row, self.trace, &mut lane.retained)?;
                        if !finished {
                            self.scheduler.advance_after_decode(handle);
                        }
                    }
                }
            }
        }
        if cancelled {
            if a.pending {
                target.cancel_row()?;
            }
            finished = true;
        }
        if let Some(file) = self.schedule.as_mut() {
            writeln!(
                file,
                "{}",
                json!({"round":self.round,"id":a.job.id,"slot":handle.slot_id.0,"generation":handle.generation,
                "phase":if prefill {"prefill"} else {"decode"},"before":before,"after":target.position(),"pending":a.pending,
                "image":is_image,
                "stages":stages,"cap":cap,"elapsed_ns":start.elapsed().as_nanos(),"job_ns":a.job.start.elapsed().as_nanos(),
                "cancelled":cancelled,"finished":finished,"generated":a.decoder.generated.len(),"cached":a.cached})
            )?;
        }
        if finished {
            self.scheduler.release(handle);
        } else {
            lane.active = Some(a);
            if prefill {
                self.scheduler.yield_prefill_turn(handle);
            }
        }
        Ok(stages)
    }
}

pub(super) fn run(
    targets: Vec<Target<'_>>,
    jobs: &mut mpsc::Receiver<Job>,
    vocab: &Vocabulary,
    stopping: &AtomicBool,
    trace: &mut Option<File>,
    schedule: &mut Option<File>,
) -> Result<()> {
    let budget = targets[0]
        .admission()
        .context("missing Inkling reservation")?
        .plan
        .fixed_kv_budget()?;
    let slots = targets.len();
    let mut scheduler = InflightBatchedScheduler::new_with_kv_budget_and_floor(
        jobs.max_capacity() as u32,
        slots as u32,
        budget,
        budget / slots as u64,
    );
    scheduler.set_prefill_chunk_tokens(1);
    let lanes = targets
        .into_iter()
        .map(|target| Lane {
            target,
            retained: Retained::default(),
            active: None,
        })
        .collect();
    let mut owner = Owner {
        scheduler,
        lanes,
        vocab,
        stopping,
        trace,
        schedule,
        round: 0,
    };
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
            if !job.tx.is_closed() && !stopping.load(Relaxed) {
                owner.admit(job)?;
            }
        }
        let step = owner
            .scheduler
            .step()
            .map_err(|e| anyhow::anyhow!("Inkling schedule failed: {e:?}"))?;
        let (mut decoders, prefill) = match step {
            SchedulerStep::Idle => continue,
            SchedulerStep::Prefill {
                handle,
                n_tokens: 1,
            } => (Vec::new(), Some(handle)),
            SchedulerStep::Decode { handles } => (handles, None),
            SchedulerStep::Mixed {
                prefill,
                n_prefill_tokens: 1,
                decode_handles,
            } => (decode_handles, Some(prefill)),
            _ => anyhow::bail!("unexpected Inkling prefill quantum"),
        };
        owner.round += 1;
        let start = Instant::now();
        let end = start + QUANTUM;
        let mut left = STAGES;
        // Finish a deferred prefill slice before starting another Mixed step
        // if one indivisible decode submission exhausted the last deadline.
        if !(owed_prefill && prefill.is_some()) && !decoders.is_empty() {
            let (reserve, until) = if prefill.is_some() {
                (STAGES / 2, start + QUANTUM / 2)
            } else {
                (0, end)
            };
            decoders.sort_unstable_by_key(|h| (h.slot_id.0 as usize + slots - next_decode) % slots);
            let width = decoders.len();
            for h in decoders {
                if Instant::now() >= until {
                    break;
                }
                // Do not spend a peer's entire time quantum on several
                // expensive visits of the first lane. One stage per peer
                // when contended; let a sole lane use all available work.
                let cap = if width == 1 { left - reserve } else { 1 };
                left -= owner.service(h, false, cap, until)?;
                next_decode = (h.slot_id.0 as usize + 1) % slots;
            }
        }
        owed_prefill = false;
        if let Some(first) = prefill {
            let fifo = owner.scheduler.prefill_quanta_fifo();
            ensure!(
                fifo.first() == Some(&(first, 1)),
                "Inkling prefill order drift"
            );
            let width = fifo.len();
            owed_prefill = true;
            for (h, _) in fifo {
                if Instant::now() >= end {
                    break;
                }
                let cap = if width == 1 { left } else { 1 };
                let used = owner.service(h, true, cap, end)?;
                left -= used;
                if used > 0 {
                    owed_prefill = false;
                }
            }
        }
    }
}

mod proof;
