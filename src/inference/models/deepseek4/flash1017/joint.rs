//! Layer-major Flash-1017 cohorts. One Engram selection and one GPU fence
//! cover all rows, but no lane borrows another lane's temporal state. Keep
//! each projection's solo shape: folding decode rows into a matrix changes
//! the reduction order and violates exact route parity.
use super::super::cache::flash1017::PendingAppend;
use super::*;

const MAX_SLOTS: usize = 4;

pub(super) struct Slot {
    arena: ForwardArena,
    cache: Cache,
}

struct Lane<'a> {
    order: usize,
    tokens: &'a [u32],
    start: usize,
    selected: std::ops::Range<usize>,
    pass: Forward<'a>,
    append: PendingAppend<'a>,
}

impl<'a> Encode<'a, '_> {
    fn select_lane(&mut self, lane: &Lane<'_>, phases: &'a [Option<Rotary>; MAX_SLOTS]) {
        self.start = lane.start;
        self.rows = lane.tokens.len();
        self.rotary = phases[lane.order].as_ref().expect("prepared lane");
    }
}

impl Flash1017 {
    pub(crate) fn slot_count(&self) -> usize {
        self.extra_slots.len() + 1
    }

    pub(crate) fn provision_slots(&mut self, count: usize) -> Result<()> {
        ensure!(
            (1..=MAX_SLOTS).contains(&count)
                && self.extra_slots.is_empty()
                && self.cache.position() == 0,
            "Flash-1017 requires a fresh verifier and one to four slots"
        );
        let device = self.ctx.device();
        let context = self.cache.plan().context();
        self.extra_slots = (1..count)
            .map(|_| {
                Ok(Slot {
                    arena: ForwardArena::allocate(device, &self.cfg, self.max_rows, context)?,
                    cache: Cache::allocate(device, self.cfg.clone(), context, self.identity)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    pub(crate) fn cache_at(&mut self, slot: usize) -> Result<&mut Cache> {
        if slot == 0 {
            return Ok(&mut self.cache);
        }
        self.extra_slots
            .get_mut(slot - 1)
            .map(|lane| &mut lane.cache)
            .context("Flash-1017 slot is not provisioned")
    }

    pub(crate) fn forward_batch(&mut self, requests: &[(usize, &[u32])]) -> Result<Vec<MlxBuffer>> {
        let mut order = [None; MAX_SLOTS];
        let mut total = 0;
        ensure!(!requests.is_empty(), "empty Flash-1017 cohort");
        for (index, &(slot, tokens)) in requests.iter().enumerate() {
            ensure!(
                slot <= self.extra_slots.len() && order[slot].replace(index).is_none(),
                "unavailable or duplicate Flash-1017 slot {slot}"
            );
            ensure!(
                !tokens.is_empty() && tokens.len() <= self.max_rows - total,
                "invalid aggregate Flash-1017 rows"
            );
            total += tokens.len();
        }
        let cfg = &self.cfg;
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
        let head = extra.engram_head_dim as usize;
        let (executor, registry) = self.ctx.split();
        let device = executor.device();
        let mut offset = 0;
        let mut phases = [const { None }; MAX_SLOTS];
        let mut lanes = Vec::with_capacity(requests.len());
        let slots = std::iter::once((&mut self.arena, &mut self.cache)).chain(
            self.extra_slots
                .iter_mut()
                .map(|s| (&mut s.arena, &mut s.cache)),
        );
        for ((arena, cache), index) in slots.zip(order) {
            let Some(index) = index else { continue };
            let tokens = requests[index].1;
            let rows = tokens.len();
            let start = cache.position();
            let pass = arena.begin_forward(start, rows)?;
            let end = offset + extra.engram.output_len(rows)?;
            let append = cache.prepare_append(
                tokens,
                None,
                Progress {
                    decoder: start + rows,
                    draft: 0,
                },
                &mut self.hashes[offset..end],
            )?;
            phases[index] = Some(Rotary::new(device, cfg, start, rows)?);
            lanes.push(Lane {
                order: index,
                tokens,
                start,
                selected: offset * head..end * head,
                pass,
                append,
            });
            offset = end;
        }
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let prefetch = self.reader.prefetch(&self.hashes[..offset])?;
        let mut session = executor
            .begin()
            .map(crate::inference::native_observation::session)?;
        let mut states: [Option<MlxBuffer>; MAX_SLOTS] = [const { None }; MAX_SLOTS];
        let encoded = (|| -> Result<()> {
            let mut graph = Encode {
                session: &mut session,
                registry,
                device,
                cfg,
                weights: GraphWeights::Target(&self.weights),
                shape: self.shape,
                start: lanes[0].start,
                rows: lanes[0].tokens.len(),
                invalid: &invalid,
                rotary: phases[lanes[0].order].as_ref().expect("first lane"),
            };
            for lane in &lanes {
                graph.select_lane(lane, &phases);
                states[lane.order] = Some(graph.embed(lane.tokens)?);
            }
            let selected = prefetch.wait()?;
            for layer in 0..cfg.layer_plans.len() {
                for lane in &mut lanes {
                    graph.select_lane(lane, &phases);
                    let state = &mut states[lane.order];
                    *state = Some(graph.layer(
                        layer,
                        lane.append.storage(),
                        &mut lane.pass,
                        state.take().expect("embedded lane"),
                        &selected[lane.selected.clone()],
                        width,
                        self.flash,
                        None,
                    )?);
                }
            }
            for lane in &mut lanes {
                graph.select_lane(lane, &phases);
                let state = &mut states[lane.order];
                *state = Some(graph.forward_logits(
                    state.as_ref().expect("last layer"),
                    lane.pass.head_pre_mix()?,
                )?);
            }
            Ok(())
        })();
        session.finish()?;
        encoded?;
        ensure!(
            invalid.as_slice::<u32>()?[0] == 0,
            "invalid Flash-1017 cohort activation, route or attention"
        );
        for lane in lanes {
            lane.append.commit();
        }
        Ok(states
            .into_iter()
            .take(requests.len())
            .map(|v| v.expect("completed lane"))
            .collect())
    }
}
