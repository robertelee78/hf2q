//! Flash-1017 inflight worker. One scheduler handle owns one complete E5
//! history. Only the GPU submission is shared; sampling and replies are not.
use super::*;
#[path = "deepseek41/step.rs"]
mod step;
#[path = "deepseek41/choice.rs"]
mod choice;
use crate::inference::models::deepseek4::flash1017::{Draft, ImageSpan, MIN_SLICE};
use crate::inference::vision::deepseek41::VisionEncoder;
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::cache::flash1017::prefix::cohort::{Cohort, Pending, Prompt};
use crate::serve::api::{
    engine_deepseek41::{vision::PromptImages, save_prompt, solo_dice, Block, Decode, Deepseek41LoadedModel, JointSpec, RequestActivity, PROMPT_IO_TIMEOUT},
    omp_trace::F5,
    registry::ModelRegistration,
    sse::GenerationEvent,
};

const FAMILY: &str = "DeepSeek-V4.1";

fn cancelled_completion(client_closed: bool, result: &Result<GenerationResult>) -> bool {
    client_closed && result.as_ref().is_err_and(|error| {
        !error.is::<crate::serve::api::omp_trace::CompletionFailure>()
    })
}

#[test]
fn joint_trace_failure_after_done_is_not_counted_as_disconnect() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let (tx, rx) = mpsc::channel(1);
    let cancellations = Arc::new(AtomicU64::new(0));
    let reply = SlotReply::deepseek_stream(tx, Some(cancellations.clone()), None);
    drop(rx);
    let trace_failure = Err(anyhow::Error::new(
        crate::serve::api::omp_trace::CompletionFailure(anyhow::anyhow!("trace write failed")),
    ));
    if cancelled_completion(reply.client_closed(), &trace_failure) {
        reply.record_client_cancellation();
    }
    assert_eq!(cancellations.load(Ordering::Relaxed), 0);
    let disconnected = Err(anyhow::anyhow!("client disconnected before terminal"));
    if cancelled_completion(reply.client_closed(), &disconnected) {
        reply.record_client_cancellation();
    }
    assert_eq!(cancellations.load(Ordering::Relaxed), 1);
}

struct Slot {
    arrival: u64,
    handle: SlotHandle,
    reply: SlotReply,
    params: SamplingParams,
    prompt: Prompt,
    pending: Pending,
    /// Images that the prompt has not read yet, and the projected rows of the
    /// next ones.
    images: Option<PromptImages>,
    encoded: Vec<ImageSpan>,
    decode: Decode,
    token: Option<u32>,
    spec: JointSpec,
}

fn events(reply: &SlotReply) -> Option<&mpsc::Sender<GenerationEvent>> {
    match reply {
        SlotReply::Unary(_) => None,
        SlotReply::Stream { events, .. } => Some(events),
    }
}

struct Worker {
    /// Prompts are read one by one, not all together.
    in_order: bool,
    owed: usize,
    /// Tokens of undivided prompts read since the running agents last wrote.
    read: usize,
    /// Arrival of the short prompt that went first since the last piece of
    /// another one finished.
    passed: Option<u64>,
    cohort: Cohort,
    draft: Option<Draft>,
    adaptive: bool,
    vision: Option<VisionEncoder>,
    slots: Vec<Option<Slot>>,
    tokenizer: tokenizers::Tokenizer,
    device: mlx_native::MlxDevice,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    registration: Option<ModelRegistration>,
    scheduler: InflightBatchedScheduler,
    supervisor: EngineSupervisor,
}

impl Worker {
    fn admit(
        &mut self,
        prompt: Vec<u32>,
        mut params: SamplingParams,
        mut reply: SlotReply,
    ) -> std::result::Result<(), SlotAwareGpuFatal> {
        let mode = match &reply {
            SlotReply::Unary(_) => "inflight-unary",
            SlotReply::Stream { .. } => "inflight-sse",
        };
        let activity = RequestActivity::new(None, mode, prompt.len(), params.max_tokens);
        if reply.client_closed() {
            activity.finish("cancelled");
            reply.record_client_cancellation();
            return Ok(());
        }
        let chat = EncodeOptions::new(ThinkingMode::Chat);
        let options = params.v41_options.as_ref().unwrap_or(&chat);
        let prepare = || -> Result<_> {
            super::super::engine_deepseek41::check_inflight_context(
                self.context,
                prompt.len(),
                params.max_tokens,
            )?;
            if prompt.is_empty()
                || params.max_tokens == 0
                || prompt.iter().any(|&id| id as usize >= self.vocab)
            {
                return Err(EngineRequestError::invalid_request(
                    "DeepSeek-V4.1 requires a valid prompt and a nonzero decode budget",
                )
                .into_anyhow());
            }
            let decode = Decode::new(
                &params,
                self.registration.as_ref(),
                events(&reply),
                prompt.len(),
                self.context,
                &self.eos,
            )?;
            Ok(decode)
        };
        let mut decode = match prepare() {
            Ok(decode) => decode,
            Err(error) => {
                let result = Err(error);
                activity.finish_result(&result, cancelled_completion(reply.client_closed(), &result));
                slot_fire_done(reply, result, false);
                return Ok(());
            }
        };
        let mut free = [0; 4];
        let mut count = 0;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.is_none() {
                free[count] = idx;
                count += 1;
            }
        }
        let mut reserve = || -> Result<SlotHandle> {
            let preferred = self.cohort.best_slot(&free[..count], &prompt, options, &params.pictures)?;
            // All physical KV is reserved up front. A flat per-token estimate
            // cannot account for the ragged shared compressor/index pools.
            let admitted = self
                .scheduler
                .admit(AdmitRequest {
                    prompt_tokens: prompt.len() as u32,
                    max_tokens: params.max_tokens as u32,
                    kv_bytes_needed: 0,
                    prompt_kv_bytes: 0,
                    preferred_slot: Some(SlotId(preferred as u32)),
                })
                .map_err(|error| anyhow::anyhow!("{FAMILY} admission failed: {error}"))?;
            admitted
                .handle
                .context("Flash-1017 missing reserved physical slot")
        };
        let handle = match reserve() {
            Ok(handle) => handle,
            Err(error) => {
                let result = Err(error);
                activity.finish_result(&result, cancelled_completion(reply.client_closed(), &result));
                slot_fire_done(reply, result, false);
                return Ok(());
            }
        };
        let idx = handle.slot_id.0 as usize;
        activity.assign_slot(handle.slot_id.0);
        decode.ui = activity.clone();
        let persistent = self.cohort.persistent() && params.pictures.is_empty();
        let mut begin = || self.cohort.begin(idx, &prompt, options, &params.pictures);
        let resumed = if persistent {
            self.supervisor.run("deepseek41_prompt_restore", PROMPT_IO_TIMEOUT, begin)
        } else {
            begin()
        };
        let pending = match resumed {
            Ok(pending) => pending,
            Err(error) => return Err(SlotAwareGpuFatal::invariant_slot(handle, reply, error)),
        };
        activity.plan(pending.cached_tokens);
        if let Some(trace) = &params.omp_trace {
            let ledger = self.cohort.committed_tokens(idx).map_err(SlotAwareGpuFatal::invariant)?;
            trace.restored(ledger, super::super::omp_trace::action(pending.source));
        }
        self.scheduler
            .advance_after_prefill(handle, pending.cached_tokens as u32);
        let mut images = params.v41_images.take().map(Arc::unwrap_or_clone);
        if let Some(images) = &mut images {
            images.release(pending.cached_tokens);
        }
        reply.accept_stream_admission();
        self.slots[idx] = Some(Slot {
            handle,
            reply,
            params,
            arrival: self.scheduler.stats().admitted_total as u64,
            prompt: Prompt::new(prompt),
            pending,
            images,
            encoded: Vec::new(),
            decode,
            spec: JointSpec::default(),
            token: None,
        });
        Ok(())
    }

    fn warmup(&mut self) -> Result<()> {
        anyhow::ensure!(
            self.scheduler.stats().admitted_total == 0,
            "Flash-1017 warmup must precede admission"
        );
        let eos = *self.eos.first().context("missing Flash-1017 EOS")?;
        let prompt = [eos; 64];
        let rows = self.cohort.max_rows().min(prompt.len());
        let count = self.slots.len();
        let lanes: Vec<_> = (0..count)
            .map(|idx| (idx, &prompt[..rows / count], &[] as &[ImageSpan], Some(0)))
            .collect();
        supervised_gpu_call(&self.supervisor, "deepseek41_joint_warmup", || {
            if let Some(draft) = &self.draft {
                self.cohort
                    .verify(&lanes, draft, |_, _| unreachable!("prompt warmup"))
            } else {
                self.cohort.forward_vision(&lanes)
            }
        })?;
        if rows / count < self.context {
            supervised_gpu_call(
                &self.supervisor,
                "deepseek41_joint_warmup_decode",
                || -> Result<()> {
                    if let Some(draft) = &self.draft {
                        let width = self
                            .cohort
                            .lane_rows()
                            .min(self.context - rows / count)
                            .min(6);
                        if width >= draft.block_size() {
                            let seeds = std::array::from_fn(|i| (i < count).then_some(eos));
                            // Exercise the sampled head too; it is the default route.
                            let dice = crate::core::token_noise::Dice {
                                seed: 0,
                                index: 0,
                                temperature: 1.0,
                            };
                            self.cohort.predict(draft, seeds, [Some(dice); 4], false)?;
                        }
                        let decode: Vec<_> = (0..count)
                            .map(|idx| (idx, &prompt[..width], &[] as &[ImageSpan], None))
                            .collect();
                        self.cohort.verify(&decode, draft, |_, _| Some(1))?;
                    } else {
                        let decode: Vec<_> = (0..count).map(|idx| (idx, &prompt[..1])).collect();
                        self.cohort.forward(&decode)?;
                    }
                    Ok(())
                },
            )?;
        }
        for idx in 0..count {
            self.cohort.reset(idx)?;
        }
        Ok(())
    }

    fn request(&mut self, request: Request) -> std::result::Result<(), SlotAwareGpuFatal> {
        match request {
            Request::Generate {
                prompt_tokens,
                params,
                reply,
            } => return self.admit(prompt_tokens, params, SlotReply::Unary(reply)),
            Request::GenerateStream {
                prompt_tokens,
                params,
                events,
                cancellation_counter,
                admission,
                soft_tokens,
                deepstack,
                positions_flat,
            } => {
                let reply = SlotReply::deepseek_stream(events, cancellation_counter, admission);
                if soft_tokens.is_empty() && deepstack.is_none() && positions_flat.is_none() {
                    return self.admit(prompt_tokens, params, reply);
                }
                slot_fire_done(
                    reply,
                    Err(anyhow::anyhow!("{FAMILY} requires native image spans")),
                    false,
                );
            }
            Request::Warmup { reply } => {
                if let Err(error) = self.warmup() {
                    return Err(SlotAwareGpuFatal::warmup(reply, error));
                }
                let _ = reply.send(Ok(()));
            }
            Request::ArmNativeObservation { nonce, reply } => {
                let result = self.supervisor.run(
                    "f2_native_arm",
                    SLOT_AWARE_GPU_TRANSACTION_TIMEOUT,
                    || {
                        crate::inference::native_observation::arm_on_worker(
                            &self.device,
                            &nonce,
                            self.scheduler.stats().admitted_total == 0,
                        )
                    },
                );
                let _ = reply.send(result);
            }
            Request::Embed { reply, .. } => {
                let _ = reply.send(Err(EngineRequestError::EmbeddingsUnsupported {
                    family: FAMILY,
                }
                .into_anyhow()));
            }
            Request::GenerateWithSoftTokens { reply, .. } => {
                let _ = reply.send(Err(anyhow::anyhow!("{FAMILY} requires native image spans")));
            }
            Request::Shutdown => unreachable!("worker loop drains accepted work"),
            control => reject_slotaware_control_request(FAMILY, control),
        }
        Ok(())
    }

    fn prune(&mut self) {
        for lane in &mut self.slots {
            if lane.as_ref().is_some_and(|s| s.reply.client_closed()) {
                let slot = lane.take().unwrap();
                self.cohort.release_encode_scratch();
                self.cohort.touch(slot.handle.slot_id.0 as usize);
                self.scheduler.release(slot.handle);
                slot.decode.ui.finish("cancelled");
                slot.reply.record_client_cancellation();
                // A cancelled prefill leaves only its prior compatible anchor;
                // the partially advanced live cursor cannot win admission.
            }
        }
    }

    fn tick(&mut self) -> std::result::Result<(), SlotAwareGpuFatal> {
        let step::Step {
            sizes,
            indices,
            logits,
            mut staged,
        } = self.submit_step().map_err(|error| SlotAwareGpuFatal {
            error,
            kind: SlotAwareFatalKind::Gpu,
            owned: Vec::new(),
        })?;
        for (idx, logits) in indices.into_iter().zip(logits) {
            let lane = &mut self.slots[idx];
            let slot = lane.as_mut().unwrap();
            // A disconnect can race the last submitted prompt row. Let prune
            // drop Pending before advance can publish the cancelled suffix.
            if slot.reply.client_closed() {
                continue;
            }
            if slot.token.is_none() {
                let complete = self
                    .cohort
                    .advance(idx, &mut slot.pending)
                    .map_err(SlotAwareGpuFatal::invariant)?;
                if self.passed != Some(slot.arrival) {
                    self.passed = None;
                }
                self.scheduler
                    .advance_after_prefill(slot.handle, sizes[idx] as u32);
                let ledger = self.cohort.committed_tokens(idx)
                    .map_err(SlotAwareGpuFatal::invariant)?;
                slot.decode.ui.prefill(ledger.len());
                if let Some(trace) = &slot.params.omp_trace {
                    trace.prefill(ledger.len(), slot.prompt.tokens().len());
                }
                if !complete {
                    continue;
                }
                slot.images = None;
                slot.encoded.clear();
                tracing::info!(slot = idx, source = ?slot.pending.source, cached_tokens = slot.pending.cached_tokens,
                    prompt_tokens = slot.prompt.tokens().len(), "DeepSeek-V4.1 prefill complete");
            }
            let sample = if let Some(staged) = staged[idx].take() {
                staged.and_then(|(consumed, next)| {
                    slot.decode.publish(events(&slot.reply))?;
                    // All except the final draw matched a nonterminal guess.
                    // The common path below handles the final draw or release.
                    for _ in 1..consumed {
                        self.scheduler.advance_after_decode(slot.handle);
                    }
                    Ok(next)
                })
            } else {
                let logits = logits
                    .context("missing Flash-1017 completion logits")
                    .map_err(SlotAwareGpuFatal::invariant)?;
                if slot.token.is_some() && self.draft.is_none() {
                    slot.decode.record_plain();
                }
                slot.decode.sample(
                    &slot.params,
                    events(&slot.reply),
                    &self.tokenizer,
                    &self.eos,
                    self.vocab,
                    logits,
                    slot.pending.cached_tokens,
                )
            };
            if let Ok(Some(token)) = sample {
                slot.token = Some(token);
                slot.prompt.drop_spent();
                self.scheduler.advance_after_decode(slot.handle);
                continue;
            }
            let mut slot = lane.take().unwrap();
            if self.draft.is_some() {
                slot.spec.report(idx, &slot.decode);
            }
            let activity = slot.decode.ui.clone();
            let result = sample.and_then(|_| {
                anyhow::ensure!(
                    !slot.reply.client_closed(),
                    "DeepSeek-V4.1 client disconnected"
                );
                let witness = slot.params.omp_trace.as_deref();
                let identity = witness.map(|_| self.cohort.identity());
                slot.decode.finish(
                    &slot.params,
                    events(&slot.reply),
                    &self.tokenizer,
                    |response| {
                        if let (Some(trace), Some(identity)) = (witness, identity) {
                            trace.complete_f5(
                                slot.prompt.tokens(),
                                self.cohort.committed_tokens(idx)?,
                                slot.pending.cached_tokens,
                                F5::new(response, identity, "joint"),
                            )?;
                        }
                        Ok(())
                    },
                )
            });
            // Not while the conversation is saved, after an answer of one token.
            slot.prompt.drop_spent();
            self.cohort.touch(idx);
            self.scheduler.release(slot.handle);
            if result.is_ok() && self.cohort.persistent() && slot.params.pictures.is_empty() {
                save_prompt(&self.supervisor, || self.cohort.save_prompt(idx))
                    .map_err(SlotAwareGpuFatal::invariant)?;
            }
            // Decode::finish owns the terminal SSE frame, including logprobs.
            let cancelled = cancelled_completion(slot.reply.client_closed(), &result);
            if cancelled {
                activity.finish("cancelled");
                slot.reply.record_client_cancellation();
            } else {
                match slot.reply {
                    SlotReply::Unary(reply) => activity.send_unary(reply, result),
                    reply => {
                        activity.finish_result(&result, false);
                        if result.is_err() {
                            slot_fire_done(reply, result, false);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn drive(
        &mut self,
        rx: &mut mpsc::Receiver<Request>,
        stats: &Arc<Mutex<SchedulerStats>>,
    ) -> std::result::Result<(), SlotAwareGpuFatal> {
        let mut draining = false;
        loop {
            self.prune();
            if let Ok(mut snapshot) = stats.lock() {
                *snapshot = self.scheduler.stats();
            }
            // Backpressure remains in the bounded receiver. Do not build an
            // unbounded second queue or let rejected work starve a live turn.
            for _ in 0..rx.max_capacity() {
                if draining || self.slots.iter().all(Option::is_some) {
                    break;
                }
                let request = if self.slots.iter().all(Option::is_none) {
                    rx.blocking_recv()
                } else {
                    match rx.try_recv() {
                        Ok(request) => Some(request),
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => None,
                    }
                };
                match request {
                    None | Some(Request::Shutdown) => {
                        rx.close();
                        draining = true;
                    }
                    Some(request) => self.request(request)?,
                }
            }
            if self.slots.iter().all(Option::is_none) {
                if draining {
                    return Ok(());
                }
                continue;
            }
            if let Ok(mut snapshot) = stats.lock() {
                *snapshot = self.scheduler.stats();
            }
            self.tick()?;
        }
    }
}

pub(super) fn run(
    model: Box<Deepseek41LoadedModel>,
    mut rx: mpsc::Receiver<Request>,
    registration: Option<ModelRegistration>,
    scheduler: InflightBatchedScheduler,
    stats: Arc<Mutex<SchedulerStats>>,
    supervisor: EngineSupervisor,
) {
    let count = model.session.slot_count();
    let adaptive = model.adaptive_draft();
    let context = model.context_limit();
    let cohort = match Cohort::new(model.session) {
        Ok(cohort) => cohort,
        Err(error) => {
            tracing::error!(%error, "Flash-1017 worker initialization failed");
            drain_with_startup_error(rx, "Flash-1017 requires freshly provisioned slots");
            return;
        }
    };
    let mut worker = Worker {
        // Where a prompt cannot stop for others, the last of several read one
        // by one would start later than when all are read together.
        in_order: (adaptive || model.draft.is_none()) && cohort.can_interleave(),
        owed: 0,
        read: 0,
        passed: None,
        vision: model.vision,
        draft: model.draft,
        adaptive,
        cohort,
        scheduler,
        registration,
        supervisor,
        slots: (0..count).map(|_| None).collect(),
        tokenizer: model.tokenizer,
        device: model.device,
        eos: model.eos_token_ids,
        context,
        vocab: model.cfg.vocab_size as usize,
    };
    if let Err(fatal) = worker.drive(&mut rx, &stats) {
        let installed = worker
            .slots
            .into_iter()
            .flatten()
            .map(|slot| (slot.handle, slot.reply))
            .collect();
        fail_stop_slotaware_worker(
            FAMILY,
            &worker.supervisor,
            &mut rx,
            &mut worker.scheduler,
            &stats,
            fatal,
            installed,
            Vec::new(),
        );
    }
}
