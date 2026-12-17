//! Flash-1017 inflight worker. One scheduler handle owns one complete E5
//! history. Only the GPU submission is shared; sampling and replies are not.
use super::*;
use crate::inference::models::deepseek4::flash1017::ImageSpan;
use crate::inference::vision::deepseek41::VisionEncoder;
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::cache::flash1017::prefix::cohort::{Cohort, Pending};
use crate::serve::api::{
    engine_deepseek41::{Decode, Deepseek41LoadedModel},
    registry::ModelRegistration,
    sse::GenerationEvent,
};

const FAMILY: &str = "DeepSeek-V4.1";

struct Slot {
    handle: SlotHandle,
    reply: SlotReply,
    params: SamplingParams,
    prompt: Vec<u32>,
    pending: Pending,
    images: Vec<ImageSpan>,
    decode: Decode,
    token: Option<u32>,
}

fn events(reply: &SlotReply) -> Option<&mpsc::Sender<GenerationEvent>> {
    match reply {
        SlotReply::Unary(_) => None,
        SlotReply::Stream { events, .. } => Some(events),
    }
}

struct Worker {
    cohort: Cohort,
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
        if reply.client_closed() {
            reply.record_client_cancellation();
            return Ok(());
        }
        let chat = EncodeOptions::new(ThinkingMode::Chat);
        let options = params.v41_options.as_ref().unwrap_or(&chat);
        let prepare = || -> Result<_> {
            let needed = prompt.len().saturating_add(params.max_tokens);
            if needed > self.context {
                return Err(EngineRequestError::context_overflow(
                    self.context,
                    needed,
                    format!(
                        "{FAMILY} prompt + completion exceeds per-slot context {}",
                        self.context
                    ),
                )
                .into_anyhow());
            }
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
        let decode = match prepare() {
            Ok(decode) => decode,
            Err(error) => {
                slot_fire_done(reply, Err(error), false);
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
            let preferred = self.cohort.best_slot(&free[..count], &prompt, options, params.vision_fingerprint)?;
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
                slot_fire_done(reply, Err(error), false);
                return Ok(());
            }
        };
        let idx = handle.slot_id.0 as usize;
        let pending = match self.cohort.begin(idx, &prompt, options, params.vision_fingerprint) {
            Ok(pending) => pending,
            Err(error) => return Err(SlotAwareGpuFatal::invariant_slot(handle, reply, error)),
        };
        if let Some(trace) = &params.omp_trace {
            let ledger = self.cohort.committed_tokens(idx).map_err(SlotAwareGpuFatal::invariant)?;
            trace.restored(ledger, super::super::omp_trace::action(pending.source));
        }
        self.scheduler
            .advance_after_prefill(handle, pending.cached_tokens as u32);
        let images = match params.v41_images.take() {
            Some(inputs) => match supervised_gpu_call(&self.supervisor, "deepseek41_vision", || {
                inputs.encode(self.vision.as_mut(), pending.cached_tokens)
            }) {
                Ok(images) => images,
                Err(error) => return Err(SlotAwareGpuFatal::invariant_slot(handle, reply, error)),
            },
            None => Vec::new(),
        };
        reply.accept_stream_admission();
        self.slots[idx] = Some(Slot {
            handle,
            reply,
            params,
            prompt,
            pending,
            images,
            decode,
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
            self.cohort.forward_vision(&lanes)
        })?;
        if rows / count < self.context {
            let decode: Vec<_> = (0..count).map(|idx| (idx, &prompt[..1])).collect();
            supervised_gpu_call(&self.supervisor, "deepseek41_joint_warmup_decode", || {
                self.cohort.forward(&decode)
            })?;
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
                self.scheduler.release(slot.handle);
                slot.reply.record_client_cancellation();
                // A cancelled prefill leaves only its prior compatible anchor;
                // the partially advanced live cursor cannot win admission.
            }
        }
    }

    fn tick(&mut self) -> std::result::Result<(), SlotAwareGpuFatal> {
        let mut sizes = [0usize; 4];
        let (indices, count, logits) = {
            let mut lanes: [(usize, &[u32], &[ImageSpan], Option<usize>); 4] =
                [(0, &[], &[], None); 4];
            let mut indices = [0; 4];
            let mut count = 0;
            let mut prompts = 0;
            let mut rows = self.cohort.max_rows();
            for slot in self.slots.iter().flatten() {
                if slot.token.is_some() {
                    rows -= 1;
                } else {
                    prompts += 1;
                }
            }
            let group = self.cohort.encode_group(
                self.slots
                    .iter()
                    .flatten()
                    .map(|s| s.token.is_none().then_some(&s.pending)),
            );
            let operation = match (prompts, self.slots.iter().flatten().count()) {
                (0, _) => "joint_decode",
                (p, n) if p == n => "cooperative_prefill",
                _ => "mixed",
            };
            for (idx, slot) in self.slots.iter().enumerate() {
                let Some(slot) = slot else { continue };
                let input = match &slot.token {
                    Some(id) => std::slice::from_ref(id),
                    None => {
                        // Reserve a decode row for every active generator and
                        // divide the remainder across prompts. Never cross the
                        // exact boundary at which E5 needs a recovery snapshot.
                        let chunk = &slot.prompt[slot.pending.next(rows / prompts, group)];
                        rows -= chunk.len();
                        prompts -= 1;
                        chunk
                    }
                };
                sizes[idx] = input.len();
                indices[count] = idx;
                let remaining = slot
                    .token
                    .is_none()
                    .then(|| slot.pending.remaining_after(input.len()));
                lanes[count] = (idx, input, &slot.images, remaining);
                count += 1;
            }
            let _trace = crate::serve::phase_trace::enabled().then(|| {
                self.scheduler.trace_transaction(
                    "deepseek41",
                    operation,
                    &self
                        .slots
                        .iter()
                        .flatten()
                        .map(|s| s.handle)
                        .collect::<Vec<_>>(),
                )
            });
            let logits = supervised_gpu_call(&self.supervisor, "deepseek41_joint", || {
                self.cohort.forward_vision(&lanes[..count])
            })
            .map_err(|error| SlotAwareGpuFatal {
                error,
                kind: SlotAwareFatalKind::Gpu,
                owned: Vec::new(),
            })?;
            tracing::debug!(operation, lanes = count, rows = ?sizes, "Flash-1017 transaction");
            (indices, count, logits)
        };
        for (&idx, logits) in indices[..count].iter().zip(logits) {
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
                self.scheduler
                    .advance_after_prefill(slot.handle, sizes[idx] as u32);
                if let Some(trace) = &slot.params.omp_trace {
                    let ledger = self.cohort.committed_tokens(idx).map_err(SlotAwareGpuFatal::invariant)?;
                    trace.prefill(ledger.len(), slot.prompt.len());
                }
                if !complete {
                    continue;
                }
                slot.images.clear();
                tracing::info!(slot = idx, source = ?slot.pending.source, cached_tokens = slot.pending.cached_tokens,
                    prompt_tokens = slot.prompt.len(), "DeepSeek-V4.1 prefill complete");
            }
            let logits = logits
                .context("missing Flash-1017 completion logits")
                .map_err(SlotAwareGpuFatal::invariant)?;
            let sample = slot.decode.sample(
                &slot.params,
                events(&slot.reply),
                &self.tokenizer,
                &self.eos,
                self.vocab,
                logits,
                slot.pending.cached_tokens,
            );
            if let Ok(Some(token)) = sample {
                slot.token = Some(token);
                self.scheduler.advance_after_decode(slot.handle);
                continue;
            }
            let slot = lane.take().unwrap();
            let result = sample.and_then(|_| {
                if let Some(trace) = &slot.params.omp_trace {
                    trace.complete(&slot.prompt, self.cohort.committed_tokens(idx)?, slot.pending.cached_tokens)?;
                }
                slot.decode
                    .finish(&slot.params, events(&slot.reply), &self.tokenizer)
            });
            self.scheduler.release(slot.handle);
            // Decode::finish owns the terminal SSE frame, including logprobs.
            if slot.reply.client_closed() && result.is_err() {
                slot.reply.record_client_cancellation();
            } else if result.is_err() || matches!(slot.reply, SlotReply::Unary(_)) {
                slot_fire_done(slot.reply, result, false);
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
    let cohort = match Cohort::new(model.session) {
        Ok(cohort) => cohort,
        Err(error) => {
            tracing::error!(%error, "Flash-1017 worker initialization failed");
            drain_with_startup_error(rx, "Flash-1017 requires freshly provisioned slots");
            return;
        }
    };
    let mut worker = Worker {
        vision: model.vision,
        cohort,
        scheduler,
        registration,
        supervisor,
        slots: (0..count).map(|_| None).collect(),
        tokenizer: model.tokenizer,
        device: model.device,
        eos: model.eos_token_ids,
        context: model
            .context_length
            .unwrap_or(model.cfg.max_position_embeddings as usize),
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
