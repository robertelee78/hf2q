//! Reserve verifier widths before dividing prompt work. Borrow prompt text
//! only from prefill slots so the sampler can stage decisions in each active
//! decoder while the target transaction still owns the cache.
use super::*;

pub(super) struct Step {
    pub(super) sizes: [usize; 4],
    pub(super) indices: [usize; 4],
    pub(super) logits: Vec<Option<mlx_native::MlxBuffer>>,
    pub(super) staged: [Option<Result<(usize, Option<u32>)>>; 4],
}

impl Worker {
    pub(super) fn submit_step(&mut self) -> Result<Step> {
        let mut blocks = [Block::default(); 4];
        let mut sizes = [0; 4];
        let mut indices = [0; 4];
        let mut count = 0;
        let mut prompts = 0;
        let mut rows = self.cohort.max_rows();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            let Some(slot) = slot else { continue };
            let Some(token) = slot.token else {
                prompts += 1;
                continue;
            };
            if let Some(draft) = &self.draft {
                let lookup = self.adaptive
                    && slot.params.vision_fingerprint.is_none()
                    && self.device.name() == "Apple M5 Ultra";
                blocks[idx] = slot.spec.prepare(
                    &mut self.cohort,
                    draft,
                    idx,
                    token,
                    &slot.decode,
                    self.context,
                    lookup,
                )?;
            }
            rows -= 1;
        }
        if let Some(draft) = &self.draft {
            let seeds = blocks.map(|block| block.seed());
            if seeds.iter().any(Option::is_some) {
                let predictions =
                    supervised_gpu_call(&self.supervisor, "deepseek41_joint_draft", || {
                        self.cohort.predict(draft, seeds)
                    })?;
                for (idx, prediction) in predictions.into_iter().enumerate() {
                    if let Some((ids, confidence)) = prediction {
                        let slot = self.slots[idx].as_mut().context("missing draft slot")?;
                        slot.spec.apply_prediction(
                            &mut blocks[idx],
                            draft,
                            ids,
                            confidence,
                            self.adaptive,
                        )?;
                    }
                }
            }
            // Every decoder already reserved its anchor. Reserve all actual
            // guesses (including copies) before dividing the prompt budget.
            for block in &blocks {
                rows -= block.inputs().len() - 1;
            }
        }
        let group = self.cohort.encode_group(
            self.slots
                .iter()
                .flatten()
                .map(|s| s.token.is_none().then_some(&s.pending)),
        );
        let active = self.slots.iter().flatten().count();
        if active == 1 {
            if let Some(width) = group {
                rows = rows.max(width);
            }
        }
        let operation = match (prompts, active) {
            (0, _) => "joint_decode",
            (p, n) if p == n => "cooperative_prefill",
            _ => "mixed",
        };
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
        let mut lanes: [(usize, &[u32], &[ImageSpan], Option<usize>); 4] = [(0, &[], &[], None); 4];
        let mut decoders = [const { None }; 4];
        let mut staged = [const { None }; 4];
        let mut solo = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            let Some(slot) = slot else { continue };
            lanes[count] = match slot.token {
                Some(_) if self.draft.is_some() => {
                    decoders[idx] = Some(slot);
                    (idx, blocks[idx].inputs(), &[], None)
                }
                Some(_) => (idx, slot.token.as_slice(), &[], None),
                None => {
                    let range = slot.pending.next(rows / prompts, group);
                    let end = range.end;
                    let chunk = &slot.prompt[range];
                    rows -= chunk.len();
                    prompts -= 1;
                    let remaining = slot.pending.remaining_after(chunk.len());
                    if active == 1 && group == Some(chunk.len()) && slot.images.is_empty() {
                        solo = Some((idx, chunk, &slot.prompt[end..end + remaining]));
                    }
                    (idx, chunk, &slot.images, Some(remaining))
                }
            };
            sizes[idx] = lanes[count].1.len();
            indices[count] = idx;
            count += 1;
        }
        let logits = supervised_gpu_call(&self.supervisor, "deepseek41_joint", || {
            if let Some((idx, chunk, suffix)) = solo {
                return self.cohort.encode_solo(idx, chunk, suffix, self.draft.as_ref());
            }
            let lanes = &lanes[..count];
            let Some(draft) = &self.draft else {
                return self.cohort.forward_vision(lanes);
            };
            self.cohort.verify(lanes, draft, |idx, logits| {
                let slot = decoders[idx].take().expect("prepared DSpark decoder");
                if slot.reply.client_closed() {
                    return None;
                }
                let result = slot.spec.stage(
                    &mut slot.decode,
                    &slot.params,
                    events(&slot.reply),
                    &self.tokenizer,
                    &self.eos,
                    self.vocab,
                    blocks[idx],
                    logits,
                    self.adaptive,
                );
                let keep = result.as_ref().ok().map(|(n, _)| *n);
                staged[idx] = Some(result);
                if slot.reply.client_closed() {
                    None
                } else {
                    keep
                }
            })
        })?;
        tracing::debug!(operation, lanes = count, rows = ?sizes, "Flash-1017 transaction");
        Ok(Step {
            sizes,
            indices,
            logits,
            staged,
        })
    }
}
