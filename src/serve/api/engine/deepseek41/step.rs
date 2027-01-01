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

impl Step {
    fn idle(index: usize) -> Self {
        Self {
            sizes: [0; 4],
            indices: [index, 0, 0, 0],
            logits: Vec::new(),
            staged: [const { None }; 4],
        }
    }
}

impl Worker {
    /// End one request whose prompt cannot continue. Its slot stays poisoned
    /// until the next admission resets it; no other slot was touched.
    fn fail_prompt(&mut self, idx: usize, error: anyhow::Error) {
        let Some(slot) = self.slots[idx].take() else {
            return;
        };
        tracing::error!(slot = idx, %error, "Flash-1017 prompt failed");
        self.cohort.release_encode_scratch();
        self.cohort.touch(idx);
        self.scheduler.release(slot.handle);
        let result = Err(error);
        slot.decode.ui.finish_result(&result, false);
        slot_fire_done(slot.reply, result, false);
    }

    /// Skip an opening that another conversation finished reading while this
    /// prompt waited for its turn.
    fn catch_up(&mut self, idx: usize) -> Result<()> {
        let Some(slot) = self.slots[idx].as_mut().filter(|s| s.token.is_none()) else {
            return Ok(());
        };
        let gained = self
            .cohort
            .catch_up(idx, &mut slot.pending, &slot.prompt)?;
        if gained > 0 {
            slot.decode.ui.plan(slot.pending.cached_tokens);
            self.scheduler.advance_after_prefill(slot.handle, gained as u32);
            if let Some(trace) = &slot.params.omp_trace {
                trace.restored(
                    self.cohort.committed_tokens(idx)?,
                    super::super::super::omp_trace::action(slot.pending.source),
                );
            }
        }
        Ok(())
    }

    /// Compute the images of a prompt's next rows just before it reads them,
    /// but at most `most` more. Whether the prompt can be read now.
    fn encode_images(&mut self, idx: usize, most: &mut usize) -> Result<bool> {
        let reach = self.cohort.max_rows();
        let Some(slot) = self.slots[idx].as_mut().filter(|s| s.token.is_none()) else {
            return Ok(true);
        };
        let Some(images) = &mut slot.images else {
            return Ok(true);
        };
        let start = slot.pending.cursor();
        images.release(start);
        images.encode(self.vision.as_mut(), &self.supervisor, start..start + reach, most, &mut slot.encoded)
    }

    pub(super) fn submit_step(&mut self) -> Result<Step> {
        let turn = self.next_turn();
        let mut included = [false; 4];
        // An image takes seconds. While an agent writes, each step computes
        // one, and a prompt that needs more sits the step out.
        let writing = turn == choice::Turn::Joint && self.slots.iter().flatten().any(|s| s.token.is_some());
        let mut images = if writing { 1 } else { usize::MAX };
        let mut order: Vec<usize> = (0..self.slots.len()).collect();
        order.sort_by_key(|&i| self.slots[i].as_ref().map(|s| s.arrival));
        for i in order {
            included[i] = self.slots[i]
                .as_ref()
                .is_some_and(|s| turn.includes(i, s.token.is_some()));
            if included[i] {
                self.catch_up(i)?;
                match self.encode_images(i, &mut images) {
                    Err(error) if !is_worker_fatal(&self.supervisor, &error) => {
                        self.fail_prompt(i, error);
                        return Ok(Step::idle(i));
                    }
                    ready => included[i] = ready?,
                }
            }
        }
        if let choice::Turn::Prompt { index, live } = turn {
            let slot = self.slots[index]
                .as_mut()
                .context("missing interrupted slot")?;
            if slot.prompt.reading() {
                // Only storage is busy. Look for new requests meanwhile.
                std::thread::sleep(Duration::from_millis(1));
                return Ok(Step::idle(index));
            }
            let group = self
                .cohort
                .encode_group(std::iter::once(Some(&slot.pending)));
            // The offer is a ceiling: read-ahead can halve even an 8192-row group.
            let span = group.map(|width| slot.pending.next(width, Some(width)));
            // Longer undivided spans hold up running agents, or a short
            // prompt that arrives. A short prompt itself stays whole: in
            // slices, every one waiting behind it would start later.
            let short = self.cohort.uncached(&slot.pending, &slot.prompt) <= choice::SHORT;
            let divide = if (live > 0 && !short) || slot.prompt.read_ahead() {
                MIN_SLICE
            } else {
                4096
            };
            if slot.prompt.parked() || span.as_ref().is_some_and(|s| s.len() >= divide)
            {
                let mut sizes = [0; 4];
                sizes[index] = span.as_ref().map_or(0, |s| s.len());
                let draft = self.draft.as_ref();
                let _trace = crate::serve::phase_trace::enabled().then(|| {
                    self.scheduler.trace_transaction(
                        "deepseek41",
                        "cooperative_prefill",
                        &[slot.handle],
                    )
                });
                let logits = supervised_gpu_call(&self.supervisor, "deepseek41_joint", || {
                    let span = span.context("lost interrupted prompt span")?;
                    self.cohort
                        .prefill_slice(index, &slot.pending, &mut slot.prompt, span, draft)
                });
                let logits = match logits {
                    Ok(logits) => logits,
                    Err(error) if is_worker_fatal(&self.supervisor, &error) => return Err(error),
                    Err(error) => {
                        self.fail_prompt(index, error);
                        return Ok(Step::idle(index));
                    }
                };
                // Record every drained transaction, but count a prompt span
                // only once, when its cache append is actually committed.
                let span_rows = sizes[index];
                if logits.is_empty() {
                    sizes[index] = 0;
                }
                tracing::debug!(
                    operation = "cooperative_prefill",
                    lanes = 1,
                    rows = ?sizes,
                    slot = index,
                    span_rows,
                    "Flash-1017 transaction"
                );
                // Running agents write a few rounds after each layer slice: an
                // agent alone gets one more, and so does a server without
                // drafting, where a round writes one token per agent.
                self.owed = 1 + usize::from(live == 1) + usize::from(self.draft.is_none());
                self.read = 0;
                return Ok(Step {
                    sizes,
                    indices: [index, 0, 0, 0],
                    logits,
                    staged: [const { None }; 4],
                });
            }
        }
        let alone = self.adaptive
            && self.slots.iter().flatten().filter(|s| s.token.is_some()).count() == 1;
        let writers = (0..self.slots.len())
            .filter(|&i| included[i] && self.slots[i].as_ref().is_some_and(|s| s.token.is_some()))
            .count();
        let shared = self.adaptive && !alone;
        let mut blocks = [Block::default(); 4];
        let mut dice = [None; 4];
        let mut sizes = [0; 4];
        let mut indices = [0; 4];
        let mut count = 0;
        let mut prompts = 0;
        let mut rows = self.cohort.max_rows();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if !included[idx] {
                continue;
            }
            let Some(slot) = slot else { continue };
            let Some(token) = slot.token else {
                // Joint work moves the cursor by its own widths.
                slot.prompt.drop_read();
                prompts += 1;
                continue;
            };
            if let Some(draft) = &self.draft {
                let lookup = self.adaptive
                    && slot.params.pictures.is_empty()
                    && mlx_native::tuned_m5(&self.device.name());
                blocks[idx] = slot.spec.prepare(
                    &mut self.cohort,
                    draft,
                    idx,
                    token,
                    &slot.decode,
                    self.context,
                    lookup,
                    shared,
                )?;
                dice[idx] = slot.decode.dice(&slot.params);
                if alone {
                    dice[idx] = dice[idx].map(solo_dice);
                }
            }
            rows -= 1;
        }
        let start = std::time::Instant::now();
        let mut drafted = false;
        if let Some(draft) = &self.draft {
            let seeds = blocks.map(|block| block.seed());
            drafted = seeds.iter().any(Option::is_some);
            if seeds.iter().any(Option::is_some) {
                let predictions =
                    supervised_gpu_call(&self.supervisor, "deepseek41_joint_draft", || {
                        self.cohort.predict(draft, seeds, dice, alone)
                    })?;
                for (idx, prediction) in predictions.into_iter().enumerate() {
                    if let Some((ids, confidence, leads)) = prediction {
                        let slot = self.slots[idx].as_mut().context("missing draft slot")?;
                        slot.spec.apply_prediction(
                            &mut blocks[idx],
                            draft,
                            ids,
                            confidence,
                            &leads,
                            alone.then_some(&self.round_cost),
                            self.adaptive,
                        )?;
                    }
                }
            }
            if shared && drafted {
                let free = blocks.iter().filter(|b| b.seed().is_none()).map(|b| b.inputs().len() - 1);
                let free = free.sum();
                let odds = std::array::from_fn(|i| self.slots.get(i)?.as_ref()?.spec.odds(&blocks[i]));
                let parts = self.shared_cost.share(writers, free, &odds);
                for (i, slot) in self.slots.iter_mut().enumerate() {
                    if let (Some(slot), Some(_)) = (slot, odds[i]) {
                        slot.spec.share(&mut blocks[i], parts[i]);
                    }
                }
            }
            // Every decoder already reserved its anchor. Reserve all actual
            // guesses (including copies) before dividing the prompt budget.
            for block in &blocks {
                rows -= block.inputs().len() - 1;
            }
        }
        let draft_time = start.elapsed();
        let chosen = || {
            self.slots
                .iter()
                .enumerate()
                .filter_map(|(i, lane)| lane.as_ref().filter(|_| included[i]))
        };
        let group = self
            .cohort
            .encode_group(chosen().map(|s| s.token.is_none().then_some(&s.pending)));
        let active = chosen().count();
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
                &chosen().map(|s| s.handle).collect::<Vec<_>>(),
            )
        });
        let mut lanes: [(usize, &[u32], &[ImageSpan], Option<usize>); 4] = [(0, &[], &[], None); 4];
        let mut decoders = [const { None }; 4];
        let mut staged = [const { None }; 4];
        let mut solo = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if !included[idx] {
                continue;
            }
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
                    let chunk = &slot.prompt.tokens()[range];
                    rows -= chunk.len();
                    prompts -= 1;
                    let remaining = slot.pending.remaining_after(chunk.len());
                    if active == 1
                        && remaining > 0
                        && group == Some(chunk.len())
                        && slot.encoded.is_empty()
                    {
                        solo = Some((idx, chunk, &slot.prompt.tokens()[end..end + remaining]));
                    }
                    (idx, chunk, &slot.encoded, Some(remaining))
                }
            };
            sizes[idx] = lanes[count].1.len();
            indices[count] = idx;
            count += 1;
        }
        let start = std::time::Instant::now();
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
        });
        let logits = match (logits, turn) {
            (Ok(logits), _) => logits,
            (Err(error), choice::Turn::Prompt { index, .. })
                if !is_worker_fatal(&self.supervisor, &error) =>
            {
                self.fail_prompt(index, error);
                return Ok(Step::idle(index));
            }
            (Err(error), _) => return Err(error),
        };
        if let choice::Turn::Prompt { index, .. } = turn {
            self.read += sizes[index];
            self.owed = usize::from(self.read >= choice::PAUSE);
        }
        let verify_time = start.elapsed();
        if shared && writers == count && writers > 0 {
            self.shared_cost.observe(
                writers,
                blocks.iter().filter(|b| b.seed().is_some()).count(),
                sizes.iter().sum::<usize>() - writers,
                staged.iter().flatten().flatten().map(|(n, _)| n).sum(),
                draft_time,
                verify_time,
            );
        }
        if alone && drafted && count == 1 {
            self.round_cost.observe(sizes[indices[0]] - 1, draft_time + verify_time);
        }
        for (slot, _) in self.slots.iter_mut().zip(&staged).filter(|(_, s)| s.is_some()) {
            if let Some(slot) = slot {
                slot.spec.add_time(draft_time, verify_time);
            }
        }
        tracing::debug!(operation, lanes = count, rows = ?sizes, "Flash-1017 transaction");
        Ok(Step {
            sizes,
            indices,
            logits,
            staged,
        })
    }
}
