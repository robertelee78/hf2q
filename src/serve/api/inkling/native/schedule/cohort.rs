//! Conversations that write share one window of the graph: a token each. Each
//! keeps its own sampler, pending token, delivery and rollback.
use super::*;

/// Guesses that a conversation asks for. `Pace` says how many it checks.
/// Several writers share the rows of a step, and there a fourth guess for
/// each did not pay for its row.
fn width(writing: usize) -> usize {
    match writing {
        1 => draft::PROPOSALS,
        _ => (graph::ROWS / writing.min(graph::LANES) - 1).min(3),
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
        let proposals = width(writing);
        let mut checked = 0;
        for (a, execution, _) in &mut jobs {
            let count = a.draft.len().min(proposals);
            // A guess can be a token whose embedding is damaged. The text
            // does not need it, and the other conversations even less.
            match execution.target().propose(&a.draft[..count]) {
                Ok(()) => {
                    a.draft_offered += count;
                    checked += count;
                }
                Err(error) => execution.target().disable_drafts(&error),
            }
            a.draft.clear();
        }
        let (mut targets, deliveries): (Vec<_>, Vec<_>) = jobs
            .iter_mut()
            .map(|(a, execution, _)| (execution.target(), &a.job.delivery))
            .unzip();
        let step = Instant::now();
        let outcomes = graph::step(&mut targets, &mut |i| {
            deliveries[i].cancelled() || self.stopping.load(Relaxed)
        })?;
        let step = step.elapsed().as_secs_f64() * 1e3;
        let mut right = 0;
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
            right += self.follow(handle)?;
        }
        if lanes == group.len() {
            self.paces[lanes - 1].record(checked, step, lanes + right);
        }
        self.draft(group, writing)
    }

    /// Remember committed rows even while other writers pause speculation.
    /// A resumed solo writer needs no replay of its target prefix.
    fn draft(&mut self, group: &[SlotHandle], writing: usize) -> Result<()> {
        // A prompt being read shares the rounds with this step. Guesses would
        // make a short one wait longer for its first word; a long one, which
        // a prompt of one tile would pass, takes many rounds anyway.
        let short = self.lanes.iter_mut().any(|lane| {
            lane.active.as_mut().is_some_and(|(a, execution)| {
                let target = execution.target();
                a.decode.is_none() && {
                    let left = a.job.req.prompt.len() - target.position();
                    !passes(target.prefill_rows(), left)
                }
            })
        });
        let each = if short { 0 } else { width(writing) };
        let pace = &mut self.paces[group.len() - 1];
        pace.drafting = None;
        let start = Instant::now();
        let mut requests = Vec::with_capacity(group.len());
        let mut none = vec![Vec::new(); group.len()];
        let mut none = none.iter_mut();
        for (i, lane) in self.lanes.iter_mut().enumerate() {
            // An answer that just ended: the next turn goes on from its rows.
            if let Some((target, _)) = &mut lane.idle {
                if group.iter().any(|handle| handle.slot_id.0 as usize == i) {
                    let tokens = none.next().context("more lanes than writers")?;
                    let chances = Vec::new();
                    requests.push(draft::Request { target, anchor: 0, count: 0, tokens, chances });
                }
                continue;
            }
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
                chances: Vec::with_capacity(count),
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
        if requests.iter().any(|request| request.count > 0) {
            pace.drafting = Some(start.elapsed().as_secs_f64() * 1e3);
            pace.choose(&mut requests);
        }
        Ok(())
    }

    /// Goes on with the rows that this window computed for proposed tokens,
    /// as long as the conversation writes just these tokens. Returns their number.
    fn follow(&mut self, handle: &SlotHandle) -> Result<usize> {
        let mut right = 0;
        loop {
            let start = Instant::now();
            let active = &mut self.lanes[handle.slot_id.0 as usize].active;
            let Some((mut a, mut execution)) = active.take_if(|(a, _)| a.handle == *handle) else {
                return Ok(right);
            };
            let before = execution.target().position();
            let token = a.next.context("missing feedback token")?;
            let Some(row) = execution.target().follow(token)? else {
                *active = Some((a, execution));
                return Ok(right);
            };
            a.draft_accepted += 1;
            right += 1;
            a.next = None;
            let service = Service::decode(start, before, 0);
            self.complete(a, execution, Poll::Ready(Some(row)), service)?;
        }
    }
}
