//! Conversations that write share one window of the graph: a token each. Each
//! keeps its own sampler, pending token, delivery and rollback.
use super::*;

fn width(writing: usize) -> usize {
    if writing == 1 {
        2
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
        let proof_window = proof::window();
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
        if std::env::var_os("INK_PROOF_CAPTURE").is_some() {
            eprintln!("PROOF_WINDOW {writing} {lanes} {proposals} {proof_window}");
        }
        for (a, execution, _) in &mut jobs {
            if let Some(tokens) = proof::oracle(&a.job.id, &a.job.req.prompt, a.decoder.generated.len(), proposals)? {
                execution.target().propose(&tokens)?;
            } else {
                let count = a.drafting.limit(a.draft.len().min(proposals), lanes);
                execution.target().propose(&a.draft[..count])?;
                a.drafting.scheduled(count);
            }
            a.draft.clear();
        }
        let (mut targets, deliveries): (Vec<_>, Vec<_>) = jobs
            .iter_mut()
            .map(|(a, execution, _)| (execution.target(), &a.job.delivery))
            .unzip();
        let target_start = Instant::now();
        let outcomes = graph::step(&mut targets, &mut |i| {
            deliveries[i].cancelled() || self.stopping.load(Relaxed)
        })?;
        let target_elapsed = target_start.elapsed();
        for ((mut a, execution, before), outcome) in jobs.into_iter().zip(outcomes) {
            a.drafting.target(target_elapsed, lanes);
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
        for handle in group {
            if let Some((a, _)) = &mut self.lanes[handle.slot_id.0 as usize].active {
                a.drafting.finish_window();
            }
        }
        self.draft(group, writing)
    }

    /// Remember committed rows even while other writers pause speculation.
    /// A resumed solo writer needs no replay of its target prefix.
    fn draft(&mut self, group: &[SlotHandle], writing: usize) -> Result<()> {
        if proof::oracle_enabled()? {
            return Ok(());
        }
        let active = self.lanes.iter().filter(|lane| {
            lane.active.as_ref().is_some_and(|(a, _)| group.contains(&a.handle))
        }).count();
        if active == 0 {
            return Ok(());
        }
        let each = width(writing);
        let mut requests = Vec::with_capacity(active);
        let mut speeds = Vec::with_capacity(active);
        let mut proof_ids = Vec::with_capacity(active);
        for lane in &mut self.lanes {
            let Some((a, execution)) = &mut lane.active else { continue; };
            let Some(anchor) = a.next.filter(|_| group.contains(&a.handle)) else { continue; };
            let count = a.decoder.draft_limit(
                &a.job.req,
                a.drafting.limit(each, active),
            );
            proof_ids.push(a.job.id.clone());
            requests.push(draft::Request {
                target: execution.target(),
                anchor,
                count,
                tokens: &mut a.draft,
            });
            speeds.push(&mut a.drafting);
        }
        let started = Instant::now();
        if draft::proof::detailed() {
            draft::proof::event(serde_json::json!({"event":"draft_begin","writing":writing,
                "participants":requests.iter().zip(&proof_ids).map(|(r,id)| {
                    serde_json::json!({"id":id,"state":r.target.optional_proof_state(),"count":r.count})
                }).collect::<Vec<_>>()}));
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
        if draft::proof::detailed() {
            draft::proof::event(serde_json::json!({"event":"draft_end","writing":writing,
                "participants":requests.iter().zip(&proof_ids).map(|(r,id)| {
                    serde_json::json!({"id":id,"state":r.target.optional_proof_state(),
                        "count":r.count,"tokens":r.tokens.len()})
                }).collect::<Vec<_>>()}));
        }
        let elapsed = started.elapsed();
        for (request, speed) in requests.iter().zip(speeds) {
            speed.drafted(elapsed, request.tokens.len());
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
            if std::env::var_os("INK_PROOF_CAPTURE").is_some() {
                eprintln!("PROOF_ACCEPT {} {} {}", a.job.id, a.decoder.generated.len(), proof::current_window());
            }
            a.drafting.accepted(start.elapsed());
            a.next = None;
            let service = Service::decode(start, before, 0);
            self.complete(a, execution, Poll::Ready(Some(row)), service)?;
        }
    }
}
