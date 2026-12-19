//! Short verification only. Encode into private commands, then populate the
//! Engram inputs for *every* lane before submitting any consumer.
use super::*;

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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        target: &mut Encode<'_, '_>,
        lane: &mut Lane<'_>,
        draft: &Draft,
        seed: &mut draft::Seed,
        mut state: MlxBuffer,
        binding: &mut gather::TailRows,
        width: usize,
        flash: bool,
        last: bool,
    ) -> Result<MlxBuffer> {
        let invalid = target.device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut scratch = MlxBufferPool::new();
        let mut graph = Encode {
            session: &mut *target.session,
            split_router: false,
            registry: &mut *target.registry,
            invalid: &invalid,
            ..*target
        };
        for layer in 1..graph.cfg.layer_plans.len() {
            state = graph.layer(
                layer,
                &mut scratch,
                lane.append.storage(),
                &mut lane.pass,
                state,
                LayerRows::Deferred(binding),
                width,
                flash,
                None,
                Some(seed.taps()),
                None,
                false,
            )?;
        }
        seed.encode(draft, lane.slot, &mut graph, true)?;
        let logits = graph.logits(&state, &lane.pass, lane.step)?;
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
        Ok(logits)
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
        // Same-queue order is not a success check. Keep all lane pools and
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
