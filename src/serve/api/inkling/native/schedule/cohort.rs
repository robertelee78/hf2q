//! Conversations that write share one window of the graph: a token each. Each
//! keeps its own sampler, pending token, delivery and rollback.
use super::*;

impl<'a, 'd> Owner<'a, 'd, '_, '_> {
    /// One token for every conversation that writes.
    pub(super) fn decode(&mut self, decoders: &[SlotHandle]) -> Result<()> {
        for group in decoders.chunks(graph::LANES) {
            self.window(group)?;
        }
        Ok(())
    }

    fn window(&mut self, group: &[SlotHandle]) -> Result<()> {
        let start = Instant::now();
        let mut jobs = Vec::with_capacity(group.len());
        for handle in group {
            let (mut a, mut execution) = self.lanes[handle.slot_id.0 as usize]
                .active
                .take()
                .context("missing Inkling lane")?;
            ensure!(
                a.handle == *handle && a.decode.is_some(),
                "stale Inkling turn"
            );
            let before = execution.target().position();
            if a.job.delivery.cancelled() || self.stopping.load(Relaxed) {
                let service = Service::decode(start, before, 0);
                self.complete(a, execution, Poll::Pending, service)?;
                continue;
            }
            let token = a.next.take().context("missing feedback token")?;
            execution.target().begin_row(token, true)?;
            jobs.push((a, execution, before));
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let lanes = jobs.len();
        let (mut targets, deliveries): (Vec<_>, Vec<_>) = jobs
            .iter_mut()
            .map(|(a, execution, _)| (execution.target(), &a.job.delivery))
            .unzip();
        let outcomes = graph::step(&mut targets, &mut |i| {
            deliveries[i].cancelled() || self.stopping.load(Relaxed)
        })?;
        for ((mut a, execution, before), outcome) in jobs.into_iter().zip(outcomes) {
            let mut service = Service::decode(start, before, lanes);
            let row = match outcome {
                graph::Outcome::Done(row) => Poll::Ready(row),
                graph::Outcome::Dropped => Poll::Pending,
                graph::Outcome::Failed(error) => {
                    eprintln!("Inkling generation failed: {error:#}");
                    a.job.delivery.ui_outcome = "failed";
                    let _ = a.job.delivery.tx.try_send(GenerationEvent::Error(
                        "Inkling could not compute the next token".into(),
                    ));
                    service.failed = true;
                    Poll::Pending
                }
            };
            self.complete(a, execution, row, service)?;
        }
        Ok(())
    }
}
