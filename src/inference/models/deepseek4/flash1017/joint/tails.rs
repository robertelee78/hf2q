//! Short verification only. Encode into private commands, then populate the
//! Engram inputs for *every* group before submitting any consumer.
use super::*;

enum Residual {
    Single(MlxBuffer),
    Shared(packed::Batch),
}

struct Tail {
    invalid: MlxBuffer,
    _scratch: MlxBufferPool,
    command: Option<mlx_native::CommandEncoder>,
}

pub(super) struct Tails(Vec<Tail>);

impl Tails {
    pub(super) fn new(count: usize) -> Self {
        Self(Vec::with_capacity(count))
    }

    // Preserve physical slot order and the gather's contiguous row ranges.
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
    ) -> Result<()> {
        let mut inputs = [const { None }; MAX_SLOTS];
        let mut ends = [0; MAX_SLOTS];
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
                    None,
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
                )?;
                Residual::Shared(batch)
            };
            inputs[first] = Some(input);
            ends[first] = end;
            first = end;
        }
        *prefix = target.submit_layer_prefix()?;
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
            )?;
        }
        // No tail may be committed until all group uploads have succeeded.
        let selected = join_rows(prefetch, true)?;
        for (first, end) in ends.into_iter().enumerate() {
            if end == 0 {
                continue;
            }
            let range = lanes[first].selected.start..lanes[end - 1].selected.end;
            bindings[first].fill(&selected[range], width)?;
        }
        Ok(())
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
    ) -> Result<()> {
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
                        LayerRows::Deferred(binding),
                        width,
                        true,
                        None,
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
                        LayerRows::Deferred(binding),
                        width,
                        packed::Capture::Verify(seeds),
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
        // wait. Unlike submit_layer_prefix we cannot commit on rotation.
        let command = if last {
            None
        } else {
            let next =
                crate::inference::native_observation::encoder(graph.device.command_encoder()?);
            Some(std::mem::replace(graph.session.encoder_mut(), next))
        };
        self.0.push(Tail {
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
        if let Err(error) = encoded {
            // The prefix is the only submitted command; abandon all private
            // tails on encode or gather failure, even the incomplete last one.
            drop(session);
            drain_prefix(prefix)?;
            return Err(error);
        }
        for tail in &mut self.0 {
            if let Some(command) = &mut tail.command {
                command.commit();
            }
        }
        // Same-queue order is not a success check. Keep all group pools and
        // flags until the last wait, including when an earlier wait failed.
        let mut status = finish_layers(session, prefix);
        for tail in &mut self.0 {
            status = status.and(drain_prefix(tail.command.take()));
        }
        status?;
        #[cfg(test)]
        SPLIT_COUNT.set(self.0.len());
        for tail in self.0 {
            ensure!(
                tail.invalid.as_slice::<u32>()?[0] == 0,
                "invalid Flash-1214 verification tail"
            );
        }
        Ok(())
    }
}
