//! Independent five-row proposal graphs, not a wider numerical schedule.
use super::*;

impl Draft {
    pub(crate) fn predict_cohort(
        &self,
        model: &mut Flash1017,
        seeds: [Option<u32>; 4],
        dice: [Option<crate::core::token_noise::Dice>; 4],
        alone: bool,
    ) -> Result<[Option<Forecast>; 4]> {
        // A second forecast supersedes any unread seed, including on failure.
        if let Some(scratch) = &mut model.encode_scratch {
            scratch.seed = None;
        }
        let mut predictions = [const { None }; 4];
        let mut remaining = seeds.iter().flatten().count();
        // An encode failure can drop a lane-local buffer before the partial
        // tail drains. Match the target's retained-reference requirement.
        let pipeline = remaining != 0
            && model.proposal_pool.is_some()
            && matches!(self.shape, DeepSeek41Shape::Dspark)
            && mlx_native::tuned_m5(&model.ctx.device().name())
            && super::super::super::submission::retained_reference_pipeline_enabled();
        if !pipeline {
            for (slot, first) in seeds.into_iter().enumerate() {
                if let Some(token) = first {
                    predictions[slot] = Some(self.predict_at(model, slot, token, dice[slot], alone)?);
                }
            }
            return Ok(predictions);
        }
        self.check_target(model)?;
        let mut inputs = [const { None }; 4];
        for (slot, first) in seeds.into_iter().enumerate() {
            let Some(token) = first else { continue };
            let cache = model.cache_at(slot)?;
            let start = self.proposal_start(cache, token)?;
            inputs[slot] = Some((start, token, cache.draft_views()?));
        }

        let preview = if remaining == 1 {
            model.forecast_seed(&seeds)?
        } else {
            None
        };
        // Even host-written pre-mixes must be distinct through the last
        // completion. One pool cycle spans every command, including errors.
        let _cycle = LayerScratch::enter(model.proposal_pool.as_mut().unwrap());
        let (executor, registry) = model.ctx.split();
        let device = executor.device();
        let mut session = crate::inference::native_observation::session(executor.begin()?);
        // At four seeds splitting attention costs more overlap than it saves.
        // Otherwise keep each attention lead and all but the final lane tail:
        // at most three leads + two tails, regardless of physical slot order,
        // and one early start.
        let lead = remaining < 4;
        let mut commands = [const { None }; 6];
        let mut free = commands.iter_mut();
        let mut outputs = [const { None }; 4];
        let rows = self.block_size();
        let encoded = (|| -> Result<()> {
            for (slot, input) in inputs.iter().enumerate() {
                let Some(&(start, first, ref rings)) = input.as_ref() else {
                    continue;
                };
                let rotary = Rotary::for_forward(device, &model.cfg, start, rows, true)?;
                let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
                let mut graph = Encode {
                    session: &mut session,
                    split_router: false,
                    joint: false,
                    tables: None,
                    registry,
                    device,
                    cfg: &model.cfg,
                    weights: GraphWeights::Draft(&self.weights),
                    served: model.served.as_ref(),
                    floor: None,
                    shape: self.shape,
                    start,
                    rows,
                    invalid: &invalid,
                    rotary: &rotary,
                };
                graph.prepare_phases(&rotary, start)?;
                if lead && remaining == seeds.iter().flatten().count() {
                    // The GPU is idle until the first command arrives. Send
                    // the phases now and encode the first attention meanwhile.
                    *free.next().expect("reserved early start") = graph.submit_layer_prefix()?;
                }
                let block = graph
                    .draft_stages(
                        first,
                        &self.weights,
                        rings,
                        None,
                        Some(&rotary),
                        HeadOutput::ProposalScratch { leads: alone },
                        dice[slot],
                        lead.then(|| free.next().expect("reserved attention lead")),
                    )?
                    .context("missing DSpark proposal")?;
                remaining -= 1;
                if remaining != 0 {
                    *free.next().expect("reserved proposal tail") = graph.submit_layer_prefix()?;
                }
                outputs[slot] = Some((invalid, block));
            }
            Ok(())
        })();
        // The lead is already in flight. Wake the reader now, not on the
        // critical path to the first submit. Even a read error must drain it.
        let pending = preview
            .filter(|_| encoded.is_ok())
            .map(|(_, count)| model.reader.prefetch_decode(&model.hashes[..count]));
        // Never short circuit a wait: queue ordering does not report the
        // status of earlier commands. No predictions escape a failed step.
        let tail = finish_step(session, true);
        let mut status = Ok(());
        for command in commands {
            status = status.and(drain_prefix(command));
        }
        status?;
        tail?;
        encoded?;
        if let Some(job) = pending {
            job?.wait()?;
        }
        for (slot, output) in outputs.into_iter().enumerate() {
            if let Some((invalid, block)) = output {
                validate_result(&self.weights, &invalid, Some(&block))?;
                predictions[slot] = Some(block.forecast()?);
            }
        }
        if let Some((token, _)) = preview {
            model
                .encode_scratch
                .as_mut()
                .expect("solo verify scratch")
                .seed = Some(token);
        }
        Ok(predictions)
    }
}
