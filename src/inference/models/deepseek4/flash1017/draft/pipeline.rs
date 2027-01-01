//! Proposals for one agent in a graph of its own, and for several in one.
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
        let count = seeds.iter().flatten().count();
        // An encode failure can drop a lane-local buffer before the partial
        // tail drains. Match the target's retained-reference requirement.
        let pipeline = count != 0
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

        if count > 1 {
            return self.predict_together(model, &inputs, dice, alone);
        }
        let (slot, (start, first, rings)) = inputs
            .into_iter()
            .enumerate()
            .find_map(|(slot, input)| Some((slot, input?)))
            .context("missing DSpark seed")?;
        let preview = model.forecast_seed(&seeds)?;
        // Even host-written pre-mixes must be distinct through the last
        // completion. One pool cycle spans every command, including errors.
        let _cycle = LayerScratch::enter(model.proposal_pool.as_mut().unwrap());
        let (executor, registry) = model.ctx.split();
        let device = executor.device();
        let mut session = crate::inference::native_observation::session(executor.begin()?);
        let mut commands = [None, None];
        let rows = self.block_size();
        let rotary = Rotary::for_forward(device, &model.cfg, start, rows, true)?;
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let encoded = (|| -> Result<DraftBlock> {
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
            let [early, lead] = &mut commands;
            // The GPU is idle until the first command arrives. Send the
            // phases now and encode the first attention meanwhile.
            *early = graph.submit_layer_prefix()?;
            graph
                .draft_stages(
                    first,
                    &self.weights,
                    &rings,
                    None,
                    Some(&rotary),
                    HeadOutput::ProposalScratch { leads: alone },
                    dice[slot],
                    Some(lead),
                )?
                .context("missing DSpark proposal")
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
        let block = encoded?;
        if let Some(job) = pending {
            job?.wait()?;
        }
        validate_result(&self.weights, &invalid, Some(&block))?;
        predictions[slot] = Some(block.forecast()?);
        if let Some((token, _)) = preview {
            model
                .encode_scratch
                .as_mut()
                .expect("solo verify scratch")
                .seed = Some(token);
        }
        Ok(predictions)
    }

    fn predict_together(
        &self,
        model: &mut Flash1017,
        inputs: &[Option<(usize, u32, [MlxBuffer; STAGES])>; 4],
        dice: [Option<crate::core::token_noise::Dice>; 4],
        alone: bool,
    ) -> Result<[Option<Forecast>; 4]> {
        let _cycle = LayerScratch::enter(model.proposal_pool.as_mut().unwrap());
        let (executor, registry) = model.ctx.split();
        let device = executor.device();
        let rows = self.block_size();
        let served = model.served.is_some();
        let mut rotary = Vec::new();
        for (slot, input) in inputs.iter().enumerate() {
            if let Some((start, first, rings)) = input {
                let phases = Rotary::for_forward(device, &model.cfg, *start, rows, served)?;
                rotary.push((slot, *start, *first, rings, phases));
            }
        }
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut session = crate::inference::native_observation::session(executor.begin()?);
        let mut started = Vec::new();
        let encoded = (|| -> Result<Vec<DraftBlock>> {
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
                start: 0,
                rows,
                invalid: &invalid,
                rotary: &rotary[0].4,
            };
            let mut seats = Vec::new();
            for (slot, start, first, rings, phases) in &rotary {
                graph.prepare_phases(phases, *start)?;
                seats.push(cohort::Seat {
                    start: *start,
                    first: *first,
                    rings,
                    phases: &phases.base,
                    dice: dice[*slot],
                });
            }
            // The GPU is idle until the first command arrives.
            started.extend(graph.submit_layer_prefix()?);
            let output = HeadOutput::ProposalScratch { leads: alone };
            graph.draft_together(&self.weights, &seats, output, &mut started)
        })();
        // Never short circuit a wait: queue ordering does not report the
        // status of earlier commands.
        let tail = finish_step(session, true);
        let mut status = Ok(());
        for command in started {
            status = status.and(drain_prefix(Some(command)));
        }
        status?;
        tail?;
        let mut predictions = [const { None }; 4];
        for (block, (slot, ..)) in encoded?.into_iter().zip(&rotary) {
            validate_result(&self.weights, &invalid, Some(&block))?;
            predictions[*slot] = Some(block.forecast()?);
        }
        Ok(predictions)
    }
}
