//! Short verification only. Encode into private commands, then populate the
//! Engram inputs for *every* group before submitting any consumer.
use super::*;

// Try each of at most four lanes first, packing the rest in physical
// order. Keep the original order unless it saves a whole command.
pub(super) fn first_lane(widths: &[usize]) -> usize {
    (0..widths.len())
        .min_by_key(|&first| {
            let mut groups = 1;
            let mut rows = widths[first];
            for (i, &width) in widths.iter().enumerate() {
                if i == first {
                    continue;
                }
                if rows + width > packed::SHORT_ROWS {
                    groups += 1;
                    rows = 0;
                }
                rows += width;
            }
            groups
        })
        .unwrap()
}

enum Residual {
    Single(MlxBuffer),
    Shared(packed::Batch),
}

struct Tail {
    invalid: MlxBuffer,
    _scratch: MlxBufferPool,
    command: Option<mlx_native::CommandEncoder>,
}

pub(super) struct Tails {
    groups: Vec<Tail>,
    submitted: usize,
}

impl Tails {
    pub(super) fn new(count: usize) -> Self {
        Self {
            groups: Vec::with_capacity(count),
            submitted: 0,
        }
    }

    // Lane order matches the contiguous ranges in the Engram gather.
    // Never split a causal verification span to fill the last few rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode<'a>(
        &mut self,
        target: &mut Encode<'a, '_>,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        draft: &Draft,
        seeds: &mut [Option<draft::Seed>; MAX_SLOTS],
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
        bindings: &mut [gather::TailRows; MAX_SLOTS],
        width: usize,
        prefetch: EngramPrefetch<'_>,
        prefix: &mut Option<mlx_native::CommandEncoder>,
        scratch: &mut MlxBufferPool,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        let mut inputs = [const { None }; MAX_SLOTS];
        let mut ends = [0; MAX_SLOTS];
        let mut groups = 0;
        let mut first = 0;
        while first < lanes.len() {
            let mut end = first + 1;
            let mut rows = lanes[first].tokens.len();
            while end < lanes.len() && rows + lanes[end].tokens.len() <= packed::SHORT_ROWS {
                rows += lanes[end].tokens.len();
                end += 1;
            }
            let group = &mut lanes[first..end];
            target.select_lane(&group[0], phases);
            let binding = LayerRows::Deferred(&mut bindings[first]);
            let input = if let [lane] = group {
                let state = target.embed(lane.tokens)?;
                let seed = seeds[lane.slot].as_ref().context("missing DSpark seed")?;
                Residual::Single(target.layer(
                    0,
                    scratch,
                    lane.append.storage(),
                    &mut lane.pass,
                    state,
                    binding,
                    width,
                    true,
                    glp,
                    Some(seed.taps()),
                    None,
                    false,
                )?)
            } else {
                // The residual and both mixes outlive every layer scratch scope.
                let batch = target.pack_lanes(group)?;
                let _layer = LayerScratch::enter(scratch);
                target.packed_layer(
                    0,
                    group,
                    phases,
                    &batch,
                    binding,
                    width,
                    packed::Capture::Verify(seeds),
                    glp,
                )?;
                Residual::Shared(batch)
            };
            inputs[first] = Some(input);
            ends[first] = end;
            groups += 1;
            first = end;
        }
        *prefix = target.submit_layer_prefix()?;
        // Only three or more groups repaid the earlier join. Keep the first
        // tail's encoding under the read; overlap its GPU work with the rest.
        let overlap = groups >= 3;
        let mut pending = Some(prefetch);
        for (first, part) in inputs.into_iter().enumerate() {
            let Some(input) = part else { continue };
            let end = ends[first];
            let last = end == lanes.len();
            self.encode_tail(
                target,
                &mut lanes[first..end],
                phases,
                draft,
                seeds,
                states,
                input,
                &mut bindings[first],
                width,
                last,
                overlap && first != 0,
                glp,
            )?;
            if (overlap && first == 0) || (!overlap && last) {
                let read = pending.take().context("verification gather already joined")?;
                let selected = join_rows(read, true)?;
                for (start, stop) in ends.iter().copied().enumerate() {
                    if stop == 0 {
                        continue;
                    }
                    // All uploads must succeed before *any* tail submits.
                    // Later groups haven't encoded their consumers yet.
                    if overlap && start > 0 {
                        let rows = lanes[start..stop].iter().map(|lane| lane.tokens.len()).sum();
                        bindings[start].reserve(target.device, rows, width)?;
                    }
                    let range = lanes[start].selected.start..lanes[stop - 1].selected.end;
                    bindings[start].fill(&selected[range], width)?;
                }
            }
            if overlap && !last {
                self.submit_pending();
                #[cfg(test)]
                ensure!(
                    FAIL_AFTER_TAILS.get() != self.submitted,
                    "injected failure after tail submission"
                );
            }
        }
        Ok(())
    }

    // Only rotated commands are here. The last group stays in the session.
    fn submit_pending(&mut self) {
        for tail in &mut self.groups[self.submitted..] {
            if let Some(command) = &mut tail.command {
                command.commit();
                self.submitted += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_tail<'a>(
        &mut self,
        target: &mut Encode<'a, '_>,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        draft: &Draft,
        seeds: &mut [Option<draft::Seed>; MAX_SLOTS],
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
        input: Residual,
        binding: &mut gather::TailRows,
        width: usize,
        last: bool,
        prepared: bool,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        fn rows(binding: &mut gather::TailRows, prepared: bool) -> LayerRows<'_> {
            if prepared {
                LayerRows::Prepared(binding)
            } else {
                LayerRows::Deferred(binding)
            }
        }
        let invalid = target.device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut scratch = MlxBufferPool::new();
        let mut graph = Encode {
            session: &mut *target.session,
            split_router: false,
            registry: &mut *target.registry,
            invalid: &invalid,
            ..*target
        };
        graph.select_lane(&lanes[0], phases);
        match input {
            Residual::Single(mut state) => {
                let lane = &mut lanes[0];
                let seed = seeds[lane.slot].as_mut().context("missing DSpark seed")?;
                for layer in 1..graph.cfg.layer_plans.len() {
                    state = graph.layer(
                        layer,
                        &mut scratch,
                        lane.append.storage(),
                        &mut lane.pass,
                        state,
                        rows(binding, prepared),
                        width,
                        true,
                        glp,
                        Some(seed.taps()),
                        None,
                        false,
                    )?;
                }
                seed.encode(draft, lane.slot, &mut graph, true)?;
                states[lane.order] = Some(graph.logits(&state, &lane.pass, lane.step)?);
            }
            Residual::Shared(batch) => {
                for layer in 1..graph.cfg.layer_plans.len() {
                    let _layer = LayerScratch::enter(&mut scratch);
                    graph.packed_layer(
                        layer,
                        lanes,
                        phases,
                        &batch,
                        rows(binding, prepared),
                        width,
                        packed::Capture::Verify(seeds),
                        glp,
                    )?;
                }
                graph.publish_rows(lanes, &batch, states)?;
                for lane in lanes {
                    graph.select_lane(lane, phases);
                    let seed = seeds[lane.slot].as_mut().context("missing DSpark seed")?;
                    seed.encode(draft, lane.slot, &mut graph, true)?;
                }
            }
        }
        // The final command stays in the session for the ordinary terminal
        // wait. Rotation alone does not authorize submission.
        let command = if last {
            None
        } else {
            let next =
                crate::inference::native_observation::encoder(graph.device.command_encoder()?);
            Some(std::mem::replace(graph.session.encoder_mut(), next))
        };
        self.groups.push(Tail {
            invalid,
            _scratch: scratch,
            command,
        });
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        session: GraphSession<'_>,
        prefix: Option<mlx_native::CommandEncoder>,
        encoded: Result<()>,
    ) -> Result<()> {
        let mut status = if encoded.is_ok() {
            self.submit_pending();
            finish_layers(session, prefix)
        } else {
            // Never submit an incomplete group. Its predecessors may already
            // be in flight, even though the terminal session must be dropped.
            drop(session);
            drain_prefix(prefix)
        };
        // Keep every pool and flag alive until *all* waits have run, even
        // when a prior command failed. Never wait an unsubmitted encoder.
        for tail in &mut self.groups[..self.submitted] {
            status = status.and(drain_prefix(tail.command.take()));
        }
        status?;
        encoded?;
        #[cfg(test)]
        SPLIT_COUNT.set(self.groups.len());
        for tail in self.groups {
            ensure!(
                tail.invalid.as_slice::<u32>()?[0] == 0,
                "invalid Flash-1214 verification tail"
            );
        }
        Ok(())
    }
}
