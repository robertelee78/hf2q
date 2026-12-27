//! Conversations that write share one window of the graph: a token each. Each
//! keeps its own sampler, pending token, delivery and rollback.
use super::*;

/// Guessed tokens that a conversation checks beside its next one.
fn width(writing: usize) -> usize {
    if writing == 1 {
        3
    } else {
        0
    }
}

impl<'a, 'd> Owner<'a, 'd, '_, '_> {
    /// One token for every conversation that writes.
    pub(super) fn decode(&mut self, decoders: &[SlotHandle]) -> Result<()> {
        for group in decoders.chunks(graph::LANES) {
            self.window(group, decoders.len())?;
        }
        Ok(())
    }

    fn window(&mut self, group: &[SlotHandle], writing: usize) -> Result<()> {
        let start = Instant::now();
        let proposals = width(writing);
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
            let guesses = a.draft.len().min(proposals);
            if guesses > 0 && !execution.target().make_room(1 + guesses)? {
                a.draft.clear();
            }
            if !execution.target().make_room(1)? {
                a.job.refuse();
                let mut service = Service::decode(start, before, 0);
                service.failed = true;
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
        for (a, execution, _) in &mut jobs {
            let count = a.draft.len().min(proposals);
            execution.target().propose(&a.draft[..count])?;
            a.draft_offered += count;
            a.draft.clear();
        }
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
        self.draft(group, writing)
    }

    /// Remember committed rows even while other writers pause speculation.
    /// A resumed solo writer needs no replay of its target prefix.
    fn draft(&mut self, group: &[SlotHandle], writing: usize) -> Result<()> {
        let active = self.lanes.iter().filter(|lane| {
            lane.active.as_ref().is_some_and(|(a, _)| group.contains(&a.handle))
        }).count();
        if active == 0 {
            return Ok(());
        }
        // A prompt being read shares the rounds with this step, and guesses
        // would make it wait longer.
        let reading = self.lanes.iter().any(|lane| {
            lane.active.as_ref().is_some_and(|(a, _)| a.decode.is_none())
        });
        let each = if reading { 0 } else { width(writing) };
        let mut requests = Vec::with_capacity(active);
        for lane in &mut self.lanes {
            let Some((a, execution)) = &mut lane.active else { continue; };
            let Some(anchor) = a.next.filter(|_| group.contains(&a.handle)) else { continue; };
            // Nothing may delay the first text, so the guesses begin after it.
            let wanted = if a.first.is_some() { each } else { 0 };
            let count = a.decoder.draft_limit(&a.job.req, wanted);
            requests.push(draft::Request {
                target: execution.target(),
                anchor,
                count,
                tokens: &mut a.draft,
            });
        }
        if let Err(error) = draft::propose(&mut requests) {
            // One encoder may have advanced several private histories before
            // failing. None of them, or their partially read proposals, survive.
            for request in &mut requests {
                request.tokens.clear();
                request.count = 0;
                request.target.disable_drafts(&error);
            }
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
            a.draft_accepted += 1;
            a.next = None;
            let service = Service::decode(start, before, 0);
            self.complete(a, execution, Poll::Ready(Some(row)), service)?;
        }
    }
}
