//! Cooperative E5 prefill. Only a completed prompt installs a reusable turn;
//! a pending request owns its recovery point until then, not a token ledger.

use std::ops::Range;

use crate::inference::models::deepseek4::flash1017::{
    Draft, Flight, ImageSpan, SpanRead, Spare, Spent, MIN_SLICE,
};

use anyhow::{ensure, Context, Result};
use crate::inference::vision::PromptPictures;

use super::resume::{copy_point, Conversations, Slot};
use super::super::storage::cut::MIN_ROWS;
use super::{
    disk, next_chunk, recovery_split, EncodeOptions, Flash1017, Key, MlxBuffer, PrefixSession,
    PrefixSource, Snapshot, Turn,
};

pub(crate) struct Cohort {
    model: Flash1017,
    max_rows: usize,
    kept: Conversations,
    clock: u64,
    /// Of the prompt read last, for the next one. A prompt that starts takes
    /// it, so this is never more than one parked span on top of the others.
    spare: Option<Spare>,
}

// Keep the interrupted append and its immutable input in the same owner.
// Cancellation drops both. Never accept a replacement slice on resume.
pub(crate) struct Prompt {
    tokens: Vec<u32>,
    flight: Option<Flight>,
    reading: Option<SpanRead>,
    spent: Option<Spent>,
}

impl Prompt {
    pub(crate) fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            flight: None,
            reading: None,
            spent: None,
        }
    }
    pub(crate) fn read_ahead(&self) -> bool {
        self.reading.is_some()
    }
    pub(crate) fn drop_read(&mut self) {
        self.reading = None;
    }
    /// The GPU has nothing to do for this prompt yet.
    pub(crate) fn reading(&self) -> bool {
        self.flight.as_ref().is_some_and(Flight::reading)
    }
    pub(crate) fn parked(&self) -> bool {
        self.flight.is_some()
    }
    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

pub(crate) struct Pending {
    pub(crate) cached_tokens: usize,
    pub(crate) source: PrefixSource,
    slot: usize,
    revision: u64,
    key: Key,
    cursor: usize,
    split: usize,
    /// The last token may be read with the rows before it.
    whole: bool,
    served_lane_rows: Option<usize>,
    end: usize,
    recovery: Option<Snapshot>,
}

impl Pending {
    fn boundary(&self) -> usize {
        // A separate forward for the last token costs as much as writing one.
        // Enough rows before it leave its restore point behind all the same.
        if self.cursor < self.split && !(self.whole && self.end - self.cursor >= MIN_ROWS) {
            self.split
        } else {
            self.end
        }
    }

    pub(crate) fn remaining_after(&self, rows: usize) -> usize {
        self.boundary() - self.cursor - rows
    }

    pub(crate) fn cursor(&self) -> usize {
        self.cursor
    }

    pub(crate) fn next(&self, budget: usize, group: Option<usize>) -> Range<usize> {
        // A terminal group includes Replay. Splitting it for read-ahead
        // would leave no next group to prefetch and change the final width.
        if group.is_some_and(|rows| rows <= budget && rows == self.boundary() - self.cursor) {
            return self.cursor..self.boundary();
        }
        prompt_range(
            self.cursor,
            self.boundary(),
            budget,
            group.or(self.served_lane_rows),
        )
    }
}

// Served projection widths and the CED recovery boundary are numerical
// inputs. Only equivalent groups may replace the lane share.
fn prompt_range(
    cursor: usize,
    boundary: usize,
    available: usize,
    served_lane_rows: Option<usize>,
) -> Range<usize> {
    let budget = served_lane_rows.map_or(available, |rows| rows.min(available));
    cursor..cursor + next_chunk(served_lane_rows.is_some(), cursor, boundary, budget)
}

impl Cohort {
    pub(crate) fn new(session: PrefixSession) -> Result<Self> {
        let count = session.slot_count();
        let PrefixSession { mut model, max_rows, mut kept } = session;
        let cache = model.cache();
        ensure!(
            kept.slots[0].turn.is_none() && cache.position() == 0 && !cache.poisoned,
            "Flash-1017 cohort requires a cold session"
        );
        ensure!(
            count <= max_rows,
            "Flash-1017 row budget smaller than slot count"
        );
        kept.slots.resize_with(count, Slot::default);
        Ok(Self { model, max_rows, kept, clock: 0, spare: None })
    }

    fn schedule(&self) -> disk::Schedule {
        disk::Schedule::Inflight {
            rows: self.max_rows,
            slots: self.kept.slots.len(),
        }
    }

    pub(crate) fn persistent(&self) -> bool {
        self.kept.store.is_some()
    }

    pub(crate) fn save_prompt(&mut self, slot: usize) -> Result<()> {
        let schedule = self.schedule();
        if let Some(store) = &mut self.kept.store {
            let cache = self.model.cache_at(slot)?;
            if let Some(turn) = &self.kept.slots[slot].turn {
                store.save(cache, turn, schedule)?;
            }
        }
        Ok(())
    }

    pub(crate) fn committed_tokens(&mut self, slot: usize) -> Result<&[u32]> {
        Ok(self.model.cache_at(slot)?.committed_tokens())
    }

    pub(crate) fn identity(&mut self) -> super::super::identity::CacheIdentity {
        self.model.cache().identity()
    }

    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub(crate) fn lane_rows(&self) -> usize {
        self.max_rows / self.kept.slots.len()
    }

    pub(crate) fn predict(
        &mut self,
        draft: &Draft,
        seeds: [Option<u32>; 4],
        dice: [Option<crate::core::token_noise::Dice>; 4],
        alone: bool,
    ) -> Result<[Option<crate::inference::models::deepseek4::flash1017::Forecast>; 4]> {
        draft.predict_cohort(&mut self.model, seeds, dice, alone)
    }

    pub(crate) fn verify(
        &mut self,
        lanes: &[(usize, &[u32], &[ImageSpan], Option<usize>)],
        draft: &Draft,
        draw: impl FnMut(usize, MlxBuffer) -> Option<usize>,
    ) -> Result<Vec<Option<MlxBuffer>>> {
        let result = self.model.verify_cohort(lanes, draft, draw);
        if result.is_err() {
            // The worker retires on any joint submission error. Also revoke
            // every participant so a late capture fault cannot expose tentative
            // tokens via an otherwise valid slot before teardown.
            for &(slot, ..) in lanes {
                if let Ok(cache) = self.model.cache_at(slot) {
                    cache.poisoned = true;
                }
            }
        }
        result
    }

    /// Rank usable E5 anchors, not arbitrary common prefixes. On a cold miss
    /// prefer an empty slot, then replace the least recently used conversation.
    pub(crate) fn best_slot(
        &mut self,
        free: &[usize],
        input: &[u32],
        options: &EncodeOptions,
        pictures: &PromptPictures,
    ) -> Result<usize> {
        let mut best = None;
        let key = Key::new(self.model.cache(), options, pictures);
        let (from, shared) = self.kept.deepest_point(&self.model, input, &key, None);
        for &slot in free {
            let cache = self.model.cache_at(slot)?;
            let turn = self.kept.slots[slot].turn.as_ref();
            let cached = turn
                .and_then(|t| t.probe(cache, input, &key))
                .map_or(0, |(_, position)| position);
            // Do not take over a conversation for less than any slot can load.
            let cached = if cached > shared { cached } else { 0 };
            // A changed prompt shares most of its slot, a new conversation
            // only an opening. With no empty slot, the first stays in place.
            let changed = slot == from && shared > cache.position() / 2;
            let idle = std::cmp::Reverse(self.kept.slots[slot].used);
            let rank = (cached, turn.is_none(), changed, idle);
            if best.is_none_or(|(_, score)| rank > score) {
                best = Some((slot, rank));
            }
        }
        best.map(|(slot, _)| slot)
            .context("no free Flash-1017 slot")
    }

    pub(crate) fn begin(
        &mut self,
        slot: usize,
        input: &[u32],
        options: &EncodeOptions,
        pictures: &PromptPictures,
    ) -> Result<Pending> {
        self.release_encode_scratch();
        let schedule = self.schedule();
        let cache = self.model.cache();
        ensure!(
            !input.is_empty() && input.len() <= cache.plan().context(),
            "invalid Flash-1017 prompt length"
        );
        ensure!(
            input.iter().all(|&id| id < cache.config.vocab_size),
            "invalid Flash-1017 prompt ID"
        );
        let key = Key::new(cache, options, pictures);
        self.clock += 1;
        self.kept.slots[slot].used = self.clock;
        let source = self.kept.resume(&mut self.model, slot, input, &key, schedule, None)?;
        let cache = self.model.cache_at(slot)?;
        let state = &mut self.kept.slots[slot];
        let cached_tokens = cache.position();
        let served = cache.identity.replay == super::super::identity::ReplayPolicy::CedLastWindow;
        let split = recovery_split(served, input.len(), cached_tokens);
        let recovery = if split == cached_tokens {
            Turn::checkpoint(cache, &state.turn)?
        } else {
            None
        };
        Ok(Pending {
            cached_tokens,
            source,
            slot,
            revision: state.revision,
            key,
            cursor: cached_tokens,
            split,
            whole: served && pictures.is_empty(),
            served_lane_rows: served.then(|| self.max_rows / self.kept.slots.len()),
            end: input.len(),
            recovery,
        })
    }

    /// The deepest opening that a prompt which has not started could take.
    fn opening(&self, pending: &Pending, prompt: &Prompt) -> (usize, usize) {
        if pending.cursor != pending.cached_tokens || prompt.parked() {
            return (pending.slot, 0);
        }
        self.kept.deepest_point(&self.model, &prompt.tokens, &pending.key, Some(pending.slot))
    }

    /// Tokens left to read, counting an opening published since admission.
    pub(crate) fn uncached(&self, pending: &Pending, prompt: &Prompt) -> usize {
        pending.end - pending.cursor.max(self.opening(pending, prompt).1)
    }

    /// Another conversation may have read this prompt's opening while it
    /// waited. Take it by the same rule as `begin`, before the first forward.
    /// Returns the tokens gained.
    pub(crate) fn catch_up(
        &mut self,
        slot: usize,
        pending: &mut Pending,
        prompt: &Prompt,
    ) -> Result<usize> {
        ensure!(
            pending.slot == slot && pending.revision == self.kept.slots[slot].revision,
            "superseded or foreign waiting prompt"
        );
        let (from, depth) = self.opening(pending, prompt);
        if depth <= pending.cursor {
            return Ok(0);
        }
        self.release_encode_scratch();
        // The copy overwrites whatever this slot's older anchors point into.
        self.kept.slots[slot].turn = None;
        pending.recovery = None;
        let saved = self.kept.saved(from);
        copy_point(&mut self.model, from, saved, slot, depth)?;
        let cache = self.model.cache_at(slot)?;
        let gained = cache.position() - pending.cached_tokens;
        pending.source = PrefixSource::Shared;
        pending.cached_tokens = cache.position();
        pending.cursor = pending.cached_tokens;
        // A point always leaves a replay window, so the split is ahead.
        pending.split =
            recovery_split(pending.served_lane_rows.is_some(), pending.end, pending.cursor);
        Ok(gained)
    }

    /// Fix one common width before assigning any lanes. Sequential offers
    /// alone let the last of three prompts take the spare quantum. Neither
    /// decoders nor a neighbour reaching Replay should wait for wider work.
    pub(crate) fn encode_group<'a>(
        &self,
        lanes: impl Iterator<Item = Option<&'a Pending>>,
    ) -> Option<usize> {
        let mut count = 0;
        let mut shortest = usize::MAX;
        for prompt in lanes {
            let pending = prompt?;
            if !pending.key.pictures.is_empty() {
                return None;
            }
            count += 1;
            shortest = shortest.min(pending.boundary() - pending.cursor);
        }
        self.model
            .encode_group(self.max_rows.checked_div(count)?, shortest)
    }

    pub(crate) fn can_interleave(&self) -> bool {
        self.model.can_interleave()
    }

    pub(crate) fn prefill_slice(
        &mut self,
        slot: usize,
        pending: &Pending,
        prompt: &mut Prompt,
        span: Range<usize>,
        draft: Option<&Draft>,
    ) -> Result<Vec<Option<MlxBuffer>>> {
        ensure!(
            pending.slot == slot
                && pending.revision == self.kept.slots[slot].revision
                && pending.key.pictures.is_empty(),
            "superseded or foreign prefill slice"
        );
        ensure!(
            span.start == pending.cursor
                && span.end <= pending.boundary()
                && pending.end == prompt.tokens.len(),
            "invalid interrupted prompt range"
        );
        if !prompt.parked() {
            let current = prompt.reading.as_ref();
            if !current.is_some_and(|r| r.covers(span.start, span.len())) {
                let mut read = self.model.read_prompt(slot, &prompt.tokens[span.clone()])?;
                read.reuse(self.spare.take());
                prompt.reading = Some(read);
            }
        }
        let remaining = pending.remaining_after(span.len());
        // The same width that the worker will offer from the next cursor.
        let ahead = match self.model.encode_group(self.max_rows, remaining) {
            Some(rows) if rows >= MIN_SLICE => span.end..span.end + rows,
            _ => 0..0,
        };
        let logits = self.model.prefill_slice(
            slot,
            pending.revision,
            &prompt.tokens[span],
            remaining,
            draft,
            &mut prompt.flight,
            &mut prompt.reading,
            &prompt.tokens[ahead],
            &mut prompt.spent,
        )?;
        // An empty result means no slot is ready for Worker::tick to advance.
        Ok(if prompt.parked() {
            Vec::new()
        } else {
            vec![logits]
        })
    }

    pub(crate) fn encode_solo(
        &mut self,
        slot: usize,
        tokens: &[u32],
        suffix: &[u32],
        draft: Option<&Draft>,
    ) -> Result<Vec<Option<MlxBuffer>>> {
        let result = self.model.encode_solo(slot, tokens, suffix, draft);
        if draft.is_some() && result.is_err() {
            // Same revocation as verify, even for a pre-submission failure.
            self.model.cache_at(slot)?.poisoned = true;
        }
        result
    }

    pub(crate) fn forward(&mut self, lanes: &[(usize, &[u32])]) -> Result<Vec<MlxBuffer>> {
        self.model.forward_batch(lanes)
    }

    pub(crate) fn forward_vision(
        &mut self,
        lanes: &[(usize, &[u32], &[ImageSpan], Option<usize>)],
    ) -> Result<Vec<Option<MlxBuffer>>> {
        self.model.serve_batch(lanes)
    }

    /// Called for each prefill lane after a successful joint forward. Only
    /// the graph's published position tells us how many rows actually ran.
    pub(crate) fn advance(&mut self, slot: usize, pending: &mut Pending) -> Result<bool> {
        let cache = self.model.cache_at(slot)?;
        let state = &mut self.kept.slots[slot];
        ensure!(
            pending.slot == slot && pending.revision == state.revision,
            "superseded or foreign Flash-1017 prefill"
        );
        let position = cache.position();
        ensure!(
            !cache.poisoned && position > pending.cursor && position <= pending.boundary(),
            "invalid Flash-1017 prefill progress"
        );
        if position == pending.split {
            pending.recovery = Turn::checkpoint(cache, &state.turn)?;
        }
        if position == pending.end {
            Turn::publish(&mut state.turn, cache, pending.key.clone(), pending.recovery.take())?;
        }
        pending.cursor = position;
        Ok(position == pending.end)
    }

    /// The first token is out: keep what reading left behind for the next
    /// prompt, unless this Mac is short of memory.
    pub(crate) fn keep_spent(&mut self, prompt: &mut Prompt) {
        if let Some(spent) = prompt.spent.take() {
            self.spare = (!crate::core::hardware::memory_is_short()).then(|| spent.into_spare());
        }
    }

    /// A conversation is in use until its answer ends. Another one then
    /// replaces the slot that has been idle longest.
    pub(crate) fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.kept.slots[slot].used = self.clock;
    }

    pub(crate) fn release_encode_scratch(&mut self) {
        self.model.release_encode_scratch();
    }

    pub(crate) fn reset(&mut self, slot: usize) -> Result<()> {
        self.release_encode_scratch();
        let cache = self.model.cache_at(slot)?;
        self.kept.slots[slot].revoke();
        cache.reset_text_slot()
    }
}
