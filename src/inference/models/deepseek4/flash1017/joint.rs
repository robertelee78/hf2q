//! Flash cohorts share one Engram selection. Short verification can split
//! the post-prefix commands by lane group, but must drain every command and
//! check all validation flags before publishing any append.
mod interleave;
pub(crate) use interleave::{Flight, SpanRead, Spare, Spent, MIN_SLICE};
mod packed;
mod sweep;
mod tails;
mod verify;
pub(super) use packed::span;

use super::super::cache::flash1017::PendingAppend;
use super::super::residency::for_rows;
use super::*;

const MAX_SLOTS: usize = 4;

fn join_rows(read: EngramPrefetch<'_>, _late: bool) -> Result<&[half::bf16]> {
    let rows = read.wait()?;
    Ok(rows)
}

fn requests<'a>(
    lanes: &'a [(usize, &'a [u32], &'a [ImageSpan], Option<usize>)],
) -> impl ExactSizeIterator<Item = (usize, &'a [u32], &'a [ImageSpan], Intent)> {
    lanes.iter().map(|&(slot, ids, images, remaining)| {
        (
            slot,
            ids,
            images,
            remaining.map_or(Intent::All, |remaining| Intent::Prompt { remaining }),
        )
    })
}

pub(super) struct Slot {
    arena: ForwardArena,
    cache: Cache,
}

enum Next {
    Encode([Option<(usize, usize)>; MAX_SLOTS]),
    Verify { slot: usize, position: usize },
}

// Only settled GPU layer temporaries. Never holds a host upload, cache row
// or output. Index by physical slot, not the caller's lane order.
pub(super) struct EncodeScratch {
    next: Next,
    // Only a receipt. The sorted selection and rows stay in the reader.
    pub(super) primed: bool,
    // A settled read for the next solo verifier only. Never a draft guess.
    pub(super) seed: Option<u32>,
    // Solo full-width residual, completely overwritten by the next gather.
    pub(super) residual: Option<MlxBuffer>,
    pub(super) pool: MlxBufferPool,
}

struct Lane<'a> {
    slot: usize,
    order: usize,
    tokens: &'a [u32],
    image: Option<&'a ImageRows>,
    start: usize,
    selected: std::ops::Range<usize>,
    step: Step,
    replaying: bool,
    cropped: Option<MlxBuffer>,
    pass: Forward<'a>,
    append: PendingAppend<'a>,
}

impl<'a> Encode<'a, '_> {
    fn first_layer_independent(&self) -> bool {
        matches!(self.shape, DeepSeek41Shape::Main)
            && mlx_native::tuned_m5(&self.device.name())
            && matches!(
                self.cfg.layer_plans.first(),
                Some(LayerPlan::Flash1017 {
                    engram_slot: None,
                    ..
                })
            )
    }

    fn select_lane(&mut self, lane: &Lane<'_>, phases: &'a [Option<Rotary>; MAX_SLOTS]) {
        self.joint = false;
        self.floor = None;
        self.start = lane.start;
        self.rows = lane.tokens.len();
        if let Some((stored, restored)) = self.tables {
            // A writing agent beside a long prompt keeps the stored form.
            self.weights = GraphWeights::Target(for_rows(stored, restored, self.rows));
        }
        self.rotary = phases[lane.order].as_ref().expect("prepared lane");
    }
}

impl Flash1017 {
    pub(crate) fn slot_count(&self) -> usize {
        self.extra_slots.len() + 1
    }

    pub(in super::super) fn encode_group(
        &self,
        available: usize,
        remaining: usize,
    ) -> Option<usize> {
        // Only the wide single-lane profile can fold the final Encode
        // steps into Replay. The cut and the last 128 rows do not move.
        let offer = if available == self.max_rows {
            self.solo_rows
        } else {
            available
        };
        let rows = if offer == 8192 && ced::wide_replay(remaining) {
            remaining
        } else {
            ced::encode_group(offer, remaining)?
        };
        self.grouped_encode_enabled().then_some(rows)
    }

    // Called only after every arena has its measured physical capacity.
    // Keep the normal lane budget for Last, verification and neighbours.
    pub(in super::super) fn bind_wide_solo(&mut self) -> Result<usize> {
        ensure!(self.max_rows == 8192, "unprovisioned wide solo arena");
        self.max_rows = 2048;
        ensure!(self.grouped_encode_enabled(), "ineligible wide solo profile");
        Ok(self.max_rows)
    }

    fn grouped_encode_enabled(&self) -> bool {
        self.max_rows == 2048
            && self.served.is_some()
            && self.flash
            && matches!(self.shape, DeepSeek41Shape::Main)
            && mlx_native::tuned_m5(&self.ctx.device().name())
    }

    pub(in super::super) fn release_encode_scratch(&mut self) {
        self.encode_scratch = None;
    }

    pub(crate) fn provision_slots(&mut self, count: usize) -> Result<()> {
        ensure!(
            (1..=MAX_SLOTS).contains(&count)
                && self.extra_slots.is_empty()
                && self.cache.position() == 0,
            "Flash-1017 requires a fresh verifier and one to four slots"
        );
        crate::serve::startup_progress::load_stage(
            crate::serve::startup_progress::LoadStage::CacheAllocation,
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

    /// One slot to copy from and another to copy to.
    pub(crate) fn cache_pair(&mut self, from: usize, to: usize) -> Result<(&Cache, &mut Cache)> {
        self.settle_ahead();
        let lanes = self.extra_slots.iter_mut().map(|lane| &mut lane.cache);
        let (mut source, mut target) = (None, None);
        for (slot, cache) in std::iter::once(&mut self.cache).chain(lanes).enumerate() {
            if slot == from {
                source = Some(&*cache);
            } else if slot == to {
                target = Some(cache);
            }
        }
        source.zip(target).context("Flash-1017 slot is not provisioned")
    }

    /// Every provisioned slot, in order.
    pub(crate) fn caches(&self) -> impl Iterator<Item = &Cache> {
        std::iter::once(&self.cache).chain(self.extra_slots.iter().map(|lane| &lane.cache))
    }

    pub(crate) fn cache_at(&mut self, slot: usize) -> Result<&mut Cache> {
        self.settle_ahead();
        if slot == 0 {
            return Ok(&mut self.cache);
        }
        self.extra_slots
            .get_mut(slot - 1)
            .map(|lane| &mut lane.cache)
            .context("Flash-1017 slot is not provisioned")
    }

    pub(crate) fn forward_batch(&mut self, requests: &[(usize, &[u32])]) -> Result<Vec<MlxBuffer>> {
        self.forward_lanes(
            requests
                .iter()
                .map(|&(slot, ids)| (slot, ids, &[][..], Intent::All)),
            None,
            None,
            &[],
        )?
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .context("missing Flash-1017 joint logits")
    }

    pub(crate) fn serve_batch(
        &mut self,
        lanes: &[(usize, &[u32], &[ImageSpan], Option<usize>)],
    ) -> Result<Vec<Option<MlxBuffer>>> {
        self.serve_cohort(lanes, None)
    }

    pub(crate) fn serve_cohort(
        &mut self,
        lanes: &[(usize, &[u32], &[ImageSpan], Option<usize>)],
        draft: Option<&Draft>,
    ) -> Result<Vec<Option<MlxBuffer>>> {
        if let (&[(slot, &[token], &[], None)], None) = (lanes, draft) {
            if self.served.is_some() && !self.identity.has_draft() {
                return Ok(vec![self.decode_alone(slot, token)?]);
            }
        }
        self.forward_lanes(requests(lanes), draft, None, &[])
    }

    /// One conversation that writes without a drafter takes the single-slot
    /// route: it starts layer zero before the Engram read and keeps its
    /// buffers from token to token.
    fn decode_alone(&mut self, slot: usize, token: u32) -> Result<Option<MlxBuffer>> {
        self.encode_scratch = None;
        let start = match slot {
            0 => self.cache.position(),
            _ => self.extra_slots.get(slot - 1).map_or(0, |lane| lane.cache.position()),
        };
        let mut turns = match self.turns.take() {
            Some(turns) => turns,
            None => ahead::Turns::new(self.ctx.device(), &self.cfg, self.cache.plan().context())?,
        };
        if !self.ahead.as_ref().is_some_and(|ahead| ahead.fits(slot, start, token)) {
            self.settle_ahead();
        }
        let ahead = self.ahead.take();
        let resumed = ahead.is_some();
        if resumed {
            turns.turn ^= 1;
        }
        self.swap_slot(slot)?;
        let (embedding, pool) = std::mem::take(&mut self.alone);
        let mut scratch = PromptScratch {
            rows: 1,
            embedding,
            pool,
            turns: Some(turns),
            ahead,
            ..Default::default()
        };
        let logits = self.forward_inner(&[token], &[], None, Step::All, None, &mut scratch);
        if logits.is_err() && resumed {
            // Layer zero has already written its row, also if the step failed
            // before its append began.
            self.cache.poison();
        }
        self.swap_slot(slot)?;
        if logits.is_ok() {
            self.alone = (scratch.embedding, scratch.pool);
            self.turns = scratch.turns;
            self.ahead = scratch.ahead.map(|ahead| ahead.of(slot));
        }
        logits
    }

    /// Whether this Mac's kernels and all matrices take [`JOINT_ROWS`].
    fn joins_rows(&self) -> bool {
        *self.joins_rows.get_or_init(|| {
            let tuned = self.served.is_some() && mlx_native::tuned_m5(&self.ctx.device().name());
            tuned && (0..self.cfg.layer_plans.len()).all(|layer| {
                let packed = ["attn_q_a", "attn_kv", "attn_q_b", "attn_output_a", "attn_output_b"]
                    .iter()
                    .chain(&["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"])
                    .all(|name| self.weights.decode_weights(&format!("blk.{layer}.{name}.weight")).is_some());
                let engram = format!("blk.{layer}.engram_kv.weight");
                packed
                    && ["gate", "up", "down"].iter().all(|op| {
                        self.weights
                            .raw_matrix_ref(&format!("blk.{layer}.ffn_{op}_exps.weight"))
                            .is_ok_and(|w| w.ggml_type == mlx_native::GgmlType::MXFP4)
                    })
                    && (self.weights.raw_matrix_ref(&engram).is_err()
                        || self.weights.decode_weights(&engram).is_some())
            })
        })
    }

    /// Trade places with the slot that the single-slot route works on.
    fn swap_slot(&mut self, slot: usize) -> Result<()> {
        if slot > 0 {
            let lane = self.extra_slots.get_mut(slot - 1);
            let lane = lane.context("Flash-1017 slot is not provisioned")?;
            std::mem::swap(&mut self.arena, &mut lane.arena);
            std::mem::swap(&mut self.cache, &mut lane.cache);
        }
        Ok(())
    }

    /// A nonterminal solo Encode group cannot draw tokens or capture draft taps.
    /// The suffix is bounded by the current recovery anchor, not the request.
    pub(in super::super) fn encode_solo(
        &mut self,
        slot: usize,
        tokens: &[u32],
        suffix: &[u32],
        draft: Option<&Draft>,
    ) -> Result<Vec<Option<MlxBuffer>>> {
        let remaining = suffix.len();
        let ahead = if remaining > tokens.len()
            && self.encode_group(self.max_rows, remaining) == Some(tokens.len())
        {
            &suffix[..tokens.len()]
        } else {
            &[]
        };
        self.forward_lanes(
            std::iter::once((slot, tokens, &[][..], Intent::Prompt { remaining })),
            draft,
            None,
            ahead,
        )
    }

    fn forward_lanes<'a>(
        &mut self,
        requests: impl ExactSizeIterator<Item = (usize, &'a [u32], &'a [ImageSpan], Intent)>,
        draft: Option<&Draft>,
        mut round: Option<verify::Round<'_>>,
        ahead: &[u32],
    ) -> Result<Vec<Option<MlxBuffer>>> {
        self.settle_ahead();
        let previous = self.encode_scratch.take();
        let lane_budget = self.max_rows / self.slot_count();
        let count = requests.len();
        let mut order = [None; MAX_SLOTS];
        let mut total = 0;
        ensure!(count > 0, "empty Flash-1017 cohort");
        ensure!(
            self.identity.has_draft() == draft.is_some(),
            "DSpark requires target capture"
        );
        if let Some(draft) = draft {
            draft.check_target(self)?;
        }
        let mut seeds = draft.map(|_| [const { None }; MAX_SLOTS]);
        let project = round.is_some()
            && self.served.is_some()
            && super::super::submission::retained_reference_pipeline_enabled();
        for (index, (slot, tokens, images, intent)) in requests.enumerate() {
            ensure!(
                slot <= self.extra_slots.len()
                    && order[slot]
                        .replace((index, tokens, images, intent))
                        .is_none(),
                "unavailable or duplicate Flash-1017 slot {slot}"
            );
            let wide = count == 1
                && images.is_empty()
                && self.solo_rows == 8192
                && match intent {
                    Intent::Prompt { remaining: 0 } => ced::wide_replay(tokens.len()),
                    Intent::Prompt { remaining } => {
                        remaining >= ced::MIN_SPAN && matches!(tokens.len(), 4096 | 8192)
                    }
                    Intent::All => false,
                }
                && self.grouped_encode_enabled();
            ensure!(
                !tokens.is_empty() && (wide || tokens.len() <= self.max_rows - total),
                "invalid aggregate Flash-1017 rows"
            );
            total += tokens.len();
        }
        // verify_cohort checks text-only decoder widths 1..=6. The accepted
        // prefix, not the number of guesses, determines the next cursor.
        let mut verifier = None;
        if project
            && count == 1
            && self.grouped_encode_enabled()
            && self.cache.plan().context() <= 1_048_576
        {
            if let Some(slot) = order
                .iter()
                .position(|r| matches!(r, Some((_, _, _, Intent::All))))
            {
                verifier = Some((slot, self.cache_at(slot)?.position()));
            }
        }
        // Agents that write together keep their small buffers between tokens.
        let writing = count > 1
            && order.iter().flatten().all(|r| r.1.len() == 1 && matches!(r.3, Intent::All));
        let checking = project
            && count > 1
            && !writing
            && order.iter().flatten().all(|r| matches!(r.3, Intent::All));
        let mut checks = if checking { std::mem::take(&mut self.checks) } else { Vec::new() };
        let mut scratch = if writing {
            std::mem::take(&mut self.alone.1)
        } else if checking {
            checks.pop().unwrap_or_else(MlxBufferPool::packed)
        } else {
            MlxBufferPool::packed()
        };
        let mut residual = None;
        let mut primed = false;
        let mut seed = None;
        if let Some(saved) = previous {
            let same = match saved.next {
                Next::Verify { slot, position } => verifier == Some((slot, position)),
                Next::Encode(next) => {
                    // Same widths, with a full replay span still available.
                    let mut same = true;
                    for (slot, request) in order.iter().enumerate() {
                        let here = match request {
                            None => None,
                            Some((_, ids, images, Intent::Prompt { remaining }))
                                if images.is_empty() && *remaining >= ced::MIN_SPAN =>
                            {
                                Some((self.cache_at(slot)?.position(), ids.len()))
                            }
                            _ => {
                                same = false;
                                break;
                            }
                        };
                        if next[slot] != here {
                            same = false;
                            break;
                        }
                    }
                    same
                }
            };
            if same {
                primed = saved.primed;
                seed = saved.seed;
                residual = saved.residual;
                scratch = saved.pool;
                // Exact buckets only. Retire untouched roots before growing
                // a score plane so old and new high-water marks don't add.
                scratch.carry_over()?;
            }
        }
        let most = if project && count > 1 && self.joins_rows() { JOINT_ROWS } else { WRITING_ROWS };
        let grouped = total >= ced::MIN_SPAN && self.grouped_encode_enabled();
        let retain = grouped;
        let cfg = &self.cfg;
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
        let head = extra.engram_head_dim as usize;
        let (executor, registry) = self.ctx.split();
        let device = executor.device();
        let independent_tails = project
            && self.flash
            && self.max_rows == 2048
            && self.cache.plan().context() <= 1_048_576
            && mlx_native::tuned_m5(&device.name())
            && matches!(self.shape, DeepSeek41Shape::Main);
        let group = project
            && count > 1
            && total == count
            && mlx_native::tuned_m5(&device.name())
            && matches!(self.shape, DeepSeek41Shape::Main)
            && order
                .iter()
                .flatten()
                .all(|(_, _, images, _)| images.is_empty());
        let mut bank = group
            .then(|| draft::PackedTaps::new(device, cfg, count))
            .transpose()?;
        // Only regroup whole, independently verified text spans. The Engram
        // reader needs each group's hashes contiguous in submission order.
        let mut front = 0;
        let mut offset = 0;
        if independent_tails
            && count >= 3
            && total > most
            && order.iter().flatten().all(|r| matches!(r.3, Intent::All))
        {
            let mut widths = [0; MAX_SLOTS];
            for (i, request) in order.iter().flatten().enumerate() {
                widths[i] = request.1.len();
            }
            front = tails::first_lane(&widths[..count], most);
            if front != 0 {
                offset = extra.engram.output_len(widths[front])?;
            }
        }
        let mut phases = [const { None }; MAX_SLOTS];
        let mut tails = [const { None }; MAX_SLOTS];
        let mut chunks = [const { None }; MAX_SLOTS];
        let mut lanes = Vec::with_capacity(count);
        let slots = std::iter::once((&mut self.arena, &mut self.cache)).chain(
            self.extra_slots
                .iter_mut()
                .map(|s| (&mut s.arena, &mut s.cache)),
        );
        let mut pools = round.as_mut().map(|r| r.pools.iter_mut());
        for (slot, (((arena, cache), request), chunk)) in
            slots.zip(order).zip(&mut chunks).enumerate()
        {
            let pool = pools.as_mut().and_then(Iterator::next);
            let Some((index, tokens, images, intent)) = request else {
                continue;
            };
            let rows = tokens.len();
            let start = cache.position();
            let step = Step::plan(cache, self.served.is_some(), rows, intent, lane_budget)?;
            let capture = matches!(intent, Intent::Prompt { remaining: 0 }) && images.is_empty();
            cache.prepare_cut(
                device,
                rows,
                self.served.as_ref().filter(|_| capture).map(|s| s.split),
            )?;
            let reads = matches!(intent, Intent::Prompt { .. }) && images.is_empty();
            cache.prepare_points(
                device,
                rows,
                self.served.as_ref().filter(|_| reads).map(|s| s.split),
            );
            tracing::debug!(
                slot,
                start,
                rows,
                ?step,
                served = self.served.is_some(),
                "Flash-1017 joint route"
            );
            let tentative = pool.is_some() && matches!(intent, Intent::All);
            let mut pass = arena.begin_forward(start, rows)?;
            if tentative && rows > 1 {
                pass.verified = pool;
            }
            *chunk = ImageRows::prepare(device, &self.weights, self.shape, cache, tokens, images)?;
            let image = chunk.as_ref();
            // Write the leading span directly into the reserved prefix. The
            // physical slot still owns its append, rotary and draft state.
            let begin = if lanes.len() == front { 0 } else { offset };
            let end = begin + extra.engram.output_len(rows)?;
            let mut draft_end = cache.progress().draft;
            if let (Some(draft), Some(seeds)) = (draft, &mut seeds) {
                if step != Step::Encode {
                    seeds[slot] = Some(draft::Seed::prepare(
                        device,
                        draft,
                        cache,
                        slot,
                        step,
                        rows,
                        self.served.is_some(),
                        tentative,
                        bank.as_ref().map(|b| (b, lanes.len())),
                    )?);
                    if !tentative {
                        draft_end = start + rows;
                    }
                }
            }
            let append = cache.prepare_append(
                tokens,
                image.map(|input| input.text.as_slice()),
                Progress {
                    decoder: step.decoder(cache, start + rows),
                    draft: draft_end,
                },
                &mut self.hashes[begin..end],
            )?;
            let rotary = Rotary::for_forward(device, cfg, start, rows, self.served.is_some())?;
            tails[index] = step.tail(&rotary, rows)?;
            phases[index] = Some(rotary);
            lanes.push(Lane {
                slot,
                order: index,
                step,
                replaying: false,
                cropped: None,
                tokens,
                image,
                start,
                selected: begin * head..end * head,
                pass,
                append,
            });
            offset = offset.max(end);
        }
        if front != 0 {
            lanes[..=front].rotate_right(1);
        }
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let hashes = &self.hashes[..offset];
        // One prompt alone: the layers before the second table need only
        // the first, so the GPU computes them while storage reads the other.
        let mut staged = match (extra.engram.layers(), self.served.as_ref()) {
            (&[1, later], Some(served))
                if count == 1
                    && !primed
                    && lanes[0].image.is_none()
                    && matches!(lanes[0].step, Step::Last | Step::Replay)
                    && (32..=8192).contains(&total)
                    && (2..served.split).contains(&(later as usize))
                    && matches!(self.shape, DeepSeek41Shape::Main)
                    && mlx_native::tuned_m5(&device.name())
                    && super::super::submission::retained_reference_pipeline_enabled() =>
            {
                Some((later as usize, Vec::new()))
            }
            _ => None,
        };
        // The buffers of the prompt before: getting new ones takes the host
        // longer than anything else that the GPU waits for here.
        let mut spare = match staged {
            Some(_) => {
                let mut spare = self.spare.take().unwrap_or_else(Spare::new);
                scratch = std::mem::take(&mut spare.scratch);
                scratch.carry_over()?;
                Some(spare)
            }
            None => None,
        };
        let cols = extra.engram.columns_per_layer();
        let table = |t: usize| -> Vec<u64> {
            hashes.chunks_exact(cols).skip(t).step_by(2).flatten().copied().collect()
        };
        let mut second = Vec::new();
        let (ready, mut prefetch) = if primed {
            // Recompute and compare every row in selection order, including
            // duplicates. Slot and position alone cannot authenticate a read.
            let rows = self
                .reader
                .prepared_rows(hashes)
                .context("joint Engram lookahead mismatch")?;
            (rows, None)
        } else if verifier.is_some() && seed == Some(lanes[0].tokens[0]) {
            let first = extra.engram.output_len(1)?;
            (
                &[][..],
                Some(self.reader.prefetch_after_seed(hashes, first)?),
            )
        } else if let Some((_, late)) = &mut staged {
            // Layer-major order: the first table alone, then the second.
            *late = table(1);
            (&[][..], Some(self.reader.prefetch_lead(&table(0))?))
        } else if lanes.iter().all(|l| l.tokens.len() == 1) {
            (&[][..], Some(self.reader.prefetch_decode(hashes)?))
        } else if checking && independent_tails && extra.engram.layers().len() == 2 {
            // Storage is slower than the first layer: the GPU waits for half
            // of the rows only.
            second = table(1);
            (&[][..], Some(self.reader.prefetch_decode(&table(0))?))
        } else {
            (&[][..], Some(self.reader.prefetch_flash1017(hashes, total)?))
        };
        let mut session = executor
            .begin()
            .map(crate::inference::native_observation::session)?;
        let mut states: [Option<MlxBuffer>; MAX_SLOTS] = [const { None }; MAX_SLOTS];
        let mut first = Vec::new();
        let mut prefix = None;
        let mut split_tails = None;
        // Outlive all command drains, including on a late read error.
        let mut bindings: [gather::TailRows; MAX_SLOTS] = Default::default();
        let solo_text = grouped && count == 1 && lanes[0].image.is_none();
        // A full lane can use the compact stream and layer-zero lead
        // without widening the replay window or splitting the router.
        let full_replay = solo_text
            && self.solo_rows == 8192
            && total == 512
            && lanes[0].step == Step::Replay;
        let whole = solo_text
            && match lanes[0].step {
                Step::Encode => matches!(total, 2048 | 4096 | 8192),
                Step::Replay => total > 2048 && ced::wide_replay(total),
                _ => false,
            };
        // Keep CPU uploads local to this submission, even across early drains.
        let mut compact_ids = [const { None }; MAX_SLOTS];
        let encoded = (|| -> Result<()> {
            let mut graph = Encode {
                session: &mut session,
                split_router: whole,
                joint: false,
                registry,
                device,
                cfg,
                weights: GraphWeights::Target(for_rows(&self.weights, &self.restored, lanes[0].tokens.len())),
                tables: Some((&self.weights, &self.restored)),
                served: self.served.as_ref(),
                floor: None,
                shape: self.shape,
                start: lanes[0].start,
                rows: lanes[0].tokens.len(),
                invalid: &invalid,
                rotary: phases[lanes[0].order].as_ref().expect("first lane"),
            };
            let decode = graph.served.is_some()
                && matches!(graph.shape, DeepSeek41Shape::Main)
                && lanes.iter().all(|lane| {
                    lane.tokens.len() == 1
                        && lane.image.is_none()
                        && matches!(lane.step, Step::All | Step::Last)
                });
            let packed = count > 1 && decode && (draft.is_none() || bank.is_some());
            // A split verifier builds its own embeddings in whole-lane groups.
            // All singleton lanes still use the shared tap bank above.
            let verify_lead = project && !decode && graph.verify_lead(&lanes);
            let split = independent_tails
                && count > 1
                && verify_lead
                && prefetch.is_some()
                && extra.engram.layers().len() == 2;
            let sweep = count == MAX_SLOTS
                && lane_budget == 512
                && graph.served.is_some()
                && self.flash
                && matches!(graph.shape, DeepSeek41Shape::Main)
                && mlx_native::tuned_m5(&device.name())
                && lanes.iter().all(|lane| {
                    lane.tokens.len() == 512 && lane.image.is_none() && lane.step == Step::Encode
                })
                && (0..cfg.layer_plans.len()).all(|i| graph.packed_experts(&format!("blk.{i}")));
            // Only the wide four-slot profile includes the compact sweep
            // in its measured reservation. Each lane owns its ID upload.
            // The sweep steers in F32 streams only.
            let compact = (whole
                || full_replay
                || (sweep && self.solo_rows == 8192 && self.glp.is_none()))
                && retain
                && compact::compacts(&self.glp)
                && graph.weights.raw_matrix_ref("token_embd.weight")?.ggml_type
                    == mlx_native::GgmlType::BF16;
            for lane in &lanes {
                graph.select_lane(lane, &phases);
                graph.prepare_phases(graph.rotary, lane.start)?;
                if compact {
                    states[lane.order] = Some(graph.embed_compact(
                        lane.tokens,
                        &mut compact_ids[lane.order],
                        residual.take(),
                    )?);
                } else if let Some(spare) = &mut spare {
                    let (old, text) = (spare.state.take(), spare.text.take());
                    let arena = graph.embed_steered(lane.tokens, old.clone(), text.clone())?;
                    let [ids, plain] = text.map_or([None, None], |old| old.map(Some));
                    spare.text = Spare::wider(ids, &arena.ids)
                        .zip(Spare::wider(plain, &arena.gathered))
                        .map(Into::into);
                    spare.state = Spare::wider(old, &arena.state);
                    states[lane.order] = Some(arena.state);
                } else if !packed && !split {
                    states[lane.order] = Some(graph.embed_target(lane.tokens, lane.image)?);
                }
            }
            if project && !packed && !split && (decode || verify_lead) {
                // The GPU is idle until the first command arrives. Send the
                // embeddings now and encode layer zero while they start.
                first.extend(graph.submit_layer_prefix()?);
            }
            if packed {
                graph.packed_decode(
                    &mut lanes,
                    &phases,
                    prefetch.expect("packed decode starts a fresh gather"),
                    width,
                    &mut states,
                    &mut first,
                    &mut prefix,
                    &mut scratch,
                    bank.as_ref(),
                    self.glp.as_ref().map(steering::Hook::from_policy),
                )?;
                if let (Some(draft), Some(seeds), Some(bank)) = (draft, &mut seeds, &mut bank) {
                    for (i, lane) in lanes.iter().enumerate() {
                        graph.select_lane(lane, &phases);
                        let seed = seeds[lane.slot].as_mut().context("missing DSpark seed")?;
                        bank.project(i, draft, lane.slot, seed, &mut graph)?;
                    }
                }
                return Ok(());
            }
            // One text encoder can submit layer zero while the two Engram
            // tables are read. Join before encoding the first consumer.
            let encode_lead = retain
                && solo_text
                && (lanes[0].step == Step::Encode || whole || full_replay)
                && graph.first_layer_independent()
                && super::super::submission::retained_reference_pipeline_enabled();
            if !split && !second.is_empty() {
                let read = prefetch.take().context("missing verification gather")?;
                prefetch = Some(read.wait_then(hashes, |_| Ok(()))?.1);
            }
            if split {
                return split_tails.insert(tails::Tails::new(std::mem::take(&mut checks))).encode(
                    &mut graph,
                    &mut lanes,
                    &phases,
                    draft.context("missing verification draft")?,
                    seeds.as_mut().context("missing DSpark seeds")?,
                    &mut states,
                    &mut bindings,
                    width,
                    most,
                    (prefetch.context("missing verification gather")?, &second, extra.engram.layers()[1] as usize),
                    &mut prefix,
                    &mut scratch,
                    self.glp.as_ref().map(steering::Hook::from_policy),
                );
            }
            let (mut selected, mut pending) = match prefetch {
                None => (ready, None),
                Some(read) if encode_lead || verify_lead || staged.is_some() => (&[][..], Some(read)),
                Some(read) => (read.wait()?, None),
            };
            // Encode both Engram layers during the read. Their uploads must
            // be filled before submitting any command that consumes them.
            // One verifier joins the read after layer zero instead: its rows
            // are mostly in memory, and the GPU needs work sooner than that.
            let checks = pending.is_some() && verifier.is_some();
            let late = pending.is_some() && count > 1 && extra.engram.layers().len() == 2;
            let mut mids = [const { None }; MAX_SLOTS];
            let sweep_layers = if sweep {
                for lane in &lanes {
                    mids[lane.order] =
                        Some(graph.hc_output(states[lane.order].as_ref().expect("embedding"))?);
                }
                graph.served.expect("served profile").split
            } else {
                0
            };
            let mut table = None;
            // It waits for the first table only. Storage reads the second
            // while the GPU computes the layers before that one.
            let columns = extra.engram.columns_per_layer();
            let mut both = None;
            // One verifier's experts also write the residual streams.
            let fuse = verify_lead
                && count == 1
                && graph.verify_fuses(&lanes)
                && !self
                    .glp
                    .as_ref()
                    .map(steering::Hook::from_policy)
                    .is_some_and(steering::Hook::calibrates);
            for layer in 0..cfg.layer_plans.len() {
                if let Some((later, ids)) = &staged {
                    let kept = &mut spare.as_mut().expect("staged prompt").gather;
                    let mut upload = |slot: usize, rows: &[half::bf16]| -> Result<MlxBuffer> {
                        let old = kept[slot].take();
                        let new = gather::gather_rows(device, old.clone(), total, width, slot, rows)?;
                        kept[slot] = Spare::wider(old, &new);
                        Ok(new)
                    };
                    if layer == 1 {
                        let read = pending.take().expect("first table");
                        let (rows, next) = read.wait_then(ids, |rows| upload(0, rows))?;
                        (table, pending) = (Some(rows), Some(next));
                    } else if layer == *later {
                        first.extend(prefix.take());
                        prefix = graph.submit_layer_prefix()?;
                        table = Some(upload(1, pending.take().expect("second table").wait()?)?);
                    }
                }
                if both.is_some() && extra.engram.layers()[1] as usize == layer {
                    let read: super::EngramPrefetch<'_> = both.take().expect("both tables");
                    selected = join_rows(read, false)?;
                }
                if layer < sweep_layers {
                    graph.sweep_layer(
                        layer,
                        &mut lanes,
                        &phases,
                        &selected,
                        width,
                        &states,
                        &mut mids,
                        self.flash,
                        &mut scratch,
                        self.glp.as_ref().map(steering::Hook::from_policy),
                    )?;
                    continue;
                }
                for lane in &mut lanes {
                    graph.select_lane(lane, &phases);
                    let state = &mut states[lane.order];
                    if matches!(lane.step, Step::Encode | Step::Replay) {
                        let split = graph.served.expect("CED profile").split;
                        if layer == split {
                            let input = state.take().expect("encoder output");
                            graph.compress_split(
                                layer,
                                lane.append.storage(),
                                &mut lane.pass,
                                &input,
                                &mut scratch,
                                self.glp.as_ref().map(steering::Hook::from_policy),
                            )?;
                            if lane.step == Step::Encode {
                                if compact && whole {
                                    residual = Some(input);
                                }
                                continue;
                            }
                            lane.cropped = ced::tail_mask(lane.image.map(|x| &x.mask), graph.rows)?;
                            *state = Some(graph.replay_tail(
                                layer,
                                &mut lane.pass,
                                &input,
                                tails[lane.order].as_ref().expect("decoder phases"),
                                self.glp.as_ref().map(steering::Hook::from_policy),
                            )?);
                            lane.replaying = true;
                        } else if layer > split {
                            if lane.step == Step::Encode {
                                continue;
                            }
                            graph.enter_tail(tails[lane.order].as_ref().expect("decoder phases"));
                        }
                    }
                    *state = Some(
                        graph.layer(
                            layer,
                            &mut scratch,
                            lane.append.storage(),
                            &mut lane.pass,
                            state.take().expect("embedded lane"),
                            if let Some(rows) = &table {
                                LayerRows::Retained(rows)
                            } else if late {
                                LayerRows::Deferred(&mut bindings[lane.order])
                            } else if pending.is_some() {
                                LayerRows::Ready(&[])
                            } else if let Some(read) = &mut both {
                                LayerRows::Ready(if extra.engram.layers()[0] as usize == layer {
                                    read.first_table(columns, 2 * columns)?
                                } else {
                                    &[]
                                })
                            } else {
                                LayerRows::Ready(&selected[lane.selected.clone()])
                            },
                            width,
                            self.flash,
                            self.glp.as_ref().map(steering::Hook::from_policy),
                            seeds
                                .as_ref()
                                .and_then(|s| s[lane.slot].as_ref())
                                .map(draft::Seed::taps),
                            lane.cropped
                                .as_ref()
                                .or_else(|| lane.image.map(|input| &input.mask)),
                            fuse,
                        )?,
                    );
                }
                if layer == 0 && (encode_lead || pending.is_some()) {
                    // Even with primed rows, overlap layer zero with encoding
                    // the tail. All Engram consumers stay in that tail.
                    if whole && total == 8192 && lanes[0].step == Step::Encode {
                        // Prepare the changed set before Metal schedules the
                        // first command following a long, fully drained span.
                        graph.device.prepare_pending_residency();
                    }
                    prefix = graph.submit_layer_prefix()?;
                    if checks && extra.engram.layers().len() == 2 {
                        both = pending.take();
                    } else if !late && !primed && staged.is_none() {
                        selected = join_rows(pending.take().expect("lead read"), false)?;
                    }
                } else if (decode || checks) && decode_cut(layer + 1) {
                    debug_assert!(pending.is_none());
                    first.extend(prefix.take());
                    prefix = graph.submit_layer_prefix()?;
                }
            }
            for lane in &mut lanes {
                graph.select_lane(lane, &phases);
                let state = &mut states[lane.order];
                if lane.step == Step::Encode {
                    continue;
                }
                if lane.replaying {
                    graph.enter_tail(tails[lane.order].as_ref().expect("decoder phases"));
                }
                if let (Some(draft), Some(seeds)) = (draft, &mut seeds) {
                    let seed = seeds[lane.slot].as_mut().context("missing DSpark seed")?;
                    lane.append.storage();
                    seed.encode(draft, lane.slot, &mut graph, project)?;
                }
                *state = Some(graph.logits(
                    state.as_ref().expect("last layer"),
                    &lane.pass,
                    lane.step,
                )?);
            }
            if let Some(read) = pending {
                // Fresh shared roots, never layer scratch. Their first GPU
                // read is ordered after this upload by the remaining commit.
                let rows = join_rows(read, true)?;
                for lane in &lanes {
                    for slot in 0..2 {
                        bindings[lane.order].fill(slot, &rows[lane.selected.clone()], width)?;
                    }
                }
            }
            Ok(())
        })();
        let prime = retain && !ahead.is_empty();
        if let Some(tails) = split_tails {
            checks = tails.finish(session, prefix, encoded)?;
        } else if prime && encoded.is_ok() {
            // Both Engram uploads now own their bytes. Reuse the same hash
            // slab and reader under the GPU tail, without publishing history.
            let submitted = session.commit();
            let prepared = (|| -> Result<()> {
                let ids = &mut self.hashes[..offset];
                lanes[0].append.preview_text(ahead, ids)?;
                self.reader.prefetch_flash1017(ids, total)?.wait()?;
                Ok(())
            })();
            let tail = drain_prefix(Some(submitted));
            drain_prefix(prefix)?;
            tail?;
            prepared?;
        } else {
            // Drain the original layer-zero command even if the second
            // submission or its tail failed. No append can settle before both.
            let writing = lanes
                .iter()
                .all(|lane| lane.step == Step::All && lane.tokens.len() <= WRITING_ROWS);
            let body = finish_layers(session, prefix, writing);
            drain_prefix(first)?;
            body?;
            encoded?;
        }
        ensure!(
            invalid.as_slice::<u32>()?[0] == 0,
            "invalid Flash-1017 cohort activation, route or attention"
        );
        let mut next = (retain
            && lanes.iter().all(|lane| lane.step == Step::Encode && lane.image.is_none()))
        .then(|| {
            let mut next = [None; MAX_SLOTS];
            for lane in &lanes {
                let rows = lane.tokens.len();
                next[lane.slot] = Some((lane.start + rows, rows));
            }
            Next::Encode(next)
        });
        for lane in lanes {
            lane.append.commit();
        }
        if let Some(round) = round {
            round.settle(
                self,
                draft.expect("verification draft"),
                seeds.as_ref().expect("verification seeds"),
                &mut states,
            )?;
            if let Some((slot, start)) = verifier {
                let position = self.cache_at(slot)?.position();
                if position > start {
                    next = Some(Next::Verify { slot, position });
                }
            }
        }
        if let Some(mut spare) = spare {
            spare.scratch = scratch;
            self.spare = (!crate::core::hardware::memory_is_short()).then_some(spare);
        } else if writing {
            self.alone.1 = scratch;
        } else if checking {
            checks.push(scratch);
            self.checks = checks;
        } else if let Some(next) = next {
            self.encode_scratch = Some(EncodeScratch {
                next,
                primed: prime,
                seed: None,
                residual,
                pool: scratch,
            });
        }
        Ok(states.into_iter().take(count).collect())
    }
}
