//! Pack only decoders at the same next logical stage. Each request keeps
//! its own sampler, pending token, delivery and rollback decision.
use super::*;

impl Owner<'_, '_, '_, '_> {
    // A row may be joined or split at any stage boundary. Never wait for a
    // neighbor, and never combine different visits of a shared physical layer.
    pub(super) fn decode(
        &mut self,
        decoders: &mut Vec<SlotHandle>,
        next: &mut usize,
        budget: usize,
        until: Instant,
    ) -> Result<usize> {
        let slots = self.lanes.len();
        decoders.sort_unstable_by_key(|h| (h.slot_id.0 as usize + slots - *next) % slots);
        let cap = if decoders.len() == 1 { budget } else { 1 };
        let mut spent = 0;
        let mut first_pair = None;
        while !decoders.is_empty() && Instant::now() < until {
            let first = decoders.remove(0);
            let mut group = [first; 4];
            let mut n = 1;
            if !decoders.is_empty() && !self.stopping.load(Relaxed) {
                if let Some(stage) = self.ready(first)? {
                    let mut i = 0;
                    while i < decoders.len() && n < group.len() {
                        if self.ready(decoders[i])? == Some(stage) {
                            group[n] = decoders.remove(i);
                            n += 1;
                        } else {
                            i += 1;
                        }
                    }
                }
            }
            spent += if n == 1 {
                self.service(first, false, cap, until)?
            } else {
                // Reserve a stage for every unserved decoder. Other lanes need
                // not be aligned for this group to finish a whole visit.
                let cap = if spent + 2 * n + decoders.len() <= budget {
                    2
                } else {
                    1
                };
                let mut used = self.joint(&group[..n], until, cap)?;
                // Two pairs a visit apart otherwise stay apart even across
                // token boundaries. Only after both got their regular turn,
                // spend spare credit on one more visit of the trailing pair.
                if n == 2 && used == 4 {
                    let pair = [group[0], group[1]];
                    if let Some(first) = first_pair {
                        if spent + used + 4 <= budget && Instant::now() < until {
                            used += self.rejoin([first, pair], until)?;
                        }
                    } else {
                        first_pair = Some(pair);
                    }
                }
                used
            };
            // Rotate past served peers, including non-adjacent ones, if the
            // last indivisible submission ran beyond its time slice.
            *next = decoders
                .first()
                .map_or((first.slot_id.0 as usize + 1) % slots, |h| {
                    h.slot_id.0 as usize
                });
        }
        Ok(spent)
    }

    fn rejoin(&mut self, pairs: [[SlotHandle; 2]; 2], until: Instant) -> Result<usize> {
        // Full body visits cannot have emitted a token. Cancellation can
        // nevertheless retire either member while the other pair runs.
        if self.stopping.load(Relaxed) {
            return Ok(0);
        }
        let stages = pairs.map(|pair| {
            pair.map(|h| {
                let (a, execution) = self.lanes[h.slot_id.0 as usize].active.as_mut()?;
                (!a.job.delivery.cancelled()).then(|| joint::stage(execution.target()))
            })
        });
        let [[Some(a), Some(_)], [Some(b), Some(_)]] = stages else {
            return Ok(0);
        };
        // Equal stages would already have formed one four-wide group.
        let trailing = if a < b { &pairs[0] } else { &pairs[1] };
        self.joint(trailing, until, 2)
    }

    fn ready(&mut self, h: SlotHandle) -> Result<Option<usize>> {
        let (a, execution) = self.lanes[h.slot_id.0 as usize]
            .active
            .as_mut()
            .context("missing Inkling decoder")?;
        ensure!(a.handle == h && a.decode.is_some(), "stale Inkling decoder");
        Ok((!a.job.delivery.cancelled()).then(|| joint::stage(execution.target())))
    }

    fn joint(&mut self, group: &[SlotHandle], end: Instant, cap: usize) -> Result<usize> {
        let start = Instant::now();
        let mut jobs = Vec::with_capacity(group.len());
        for handle in group {
            let (mut a, mut execution) = self.lanes[handle.slot_id.0 as usize]
                .active
                .take()
                .context("missing joint lane")?;
            let target = execution.target();
            let before = target.position();
            if !a.pending {
                target.begin_row(a.next.take().context("missing feedback token")?, true)?;
                a.pending = true;
            }
            jobs.push((a, execution, before));
        }
        let mut targets: Vec<_> = jobs
            .iter_mut()
            .map(|(_, execution, _)| execution.target())
            .collect();
        let cap = if joint::stage(targets[0]) % 2 == 0 {
            cap
        } else {
            1
        };
        let step = joint::resume(&mut targets, cap, Some(end))?;
        let stages = step.width.stages();
        let mut rows = step.rows.map(Vec::into_iter);
        for (index, (a, execution, before)) in jobs.into_iter().enumerate() {
            let row = match &mut rows {
                Poll::Pending => Poll::Pending,
                Poll::Ready(iter) => {
                    Poll::Ready(Some(iter.next().context("missing joint decoder row")?))
                }
            };
            self.complete(
                a,
                execution,
                row,
                Service {
                    start,
                    before,
                    prefill: false,
                    is_image: false,
                    stages,
                    cap,
                    joint: Some((&step.width, index)),
                },
            )?;
        }
        Ok(stages * group.len())
    }
}
