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
            execution.target().propose(&std::mem::take(&mut a.draft))?;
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
                    a.fail("Inkling could not write the next token", &error);
                    service.failed = true;
                    Poll::Pending
                }
            };
            self.complete(a, execution, row, service)?;
        }
        for handle in group {
            self.follow(handle)?;
        }
        self.draft(group)
    }

    /// Guesses the tokens after the next one of every conversation that goes
    /// on writing, while the rows of this window are still there.
    fn draft(&mut self, group: &[SlotHandle]) -> Result<()> {
        let mut requests = Vec::with_capacity(group.len());
        let mut drafts = Vec::with_capacity(group.len());
        for lane in &mut self.lanes {
            let Some((a, execution)) = &mut lane.active else {
                continue;
            };
            let Some(anchor) = a.next.filter(|_| group.contains(&a.handle)) else {
                continue;
            };
            let target = execution.target();
            requests.push(draft::Request {
                target,
                anchor,
                count: 0,
            });
            drafts.push(&mut a.draft);
        }
        let each = match requests.len() {
            0 => return Ok(()),
            1 => draft::PROPOSALS,
            n => graph::ROWS / n - 1,
        };
        for request in &mut requests {
            request.count = each;
        }
        for (to, tokens) in drafts.into_iter().zip(draft::propose(&mut requests)?) {
            *to = tokens;
        }
        Ok(())
    }

    /// Goes on with the rows that this window computed for proposed tokens,
    /// as long as the conversation writes just these tokens.
    fn follow(&mut self, handle: &SlotHandle) -> Result<()> {
        loop {
            let start = Instant::now();
            let active = &mut self.lanes[handle.slot_id.0 as usize].active;
            let Some((mut a, mut execution)) = active.take_if(|(a, _)| a.handle == *handle) else {
                return Ok(());
            };
            let before = execution.target().position();
            let token = a.next.context("missing feedback token")?;
            let Some(row) = execution.target().follow(token)? else {
                *active = Some((a, execution));
                return Ok(());
            };
            a.next = None;
            let service = Service::decode(start, before, 0);
            self.complete(a, execution, Poll::Ready(Some(row)), service)?;
        }
    }
}
