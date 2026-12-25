//! Cooperative E5 prefill. Only a completed prompt installs a reusable turn;
//! a pending request owns its recovery point until then, not a token ledger.

use std::ops::Range;

use crate::inference::models::deepseek4::flash1017::{
    Draft, Flight, ImageSpan, SpanRead, MIN_SLICE,
};

use anyhow::{ensure, Context, Result};
use crate::inference::vision::PromptPictures;

use super::{
    disk, next_chunk, shelf, recovery_split, EncodeOptions, Flash1017, Key, MlxBuffer, PrefixSession,
    PrefixSource, Snapshot, Turn,
};

#[cfg(test)]
mod tests;

pub(crate) struct Cohort {
    model: Flash1017,
    max_rows: usize,
    slots: Vec<Slot>,
    clock: u64,
    shelf: shelf::Shelf,
    store: Option<disk::Store>,
}

#[derive(Default)]
struct Slot {
    revision: u64,
    used: u64,
    turn: Option<Turn>,
}

impl Slot {
    // A cancelled request must not publish after this slot has been reassigned.
    fn revoke(&mut self) -> Option<Turn> {
        self.revision += 1;
        self.turn.take()
    }
}

// Keep the interrupted append and its immutable input in the same owner.
// Cancellation drops both. Never accept a replacement slice on resume.
pub(crate) struct Prompt {
    tokens: Vec<u32>,
    flight: Option<Flight>,
    reading: Option<SpanRead>,
}

impl Prompt {
    pub(crate) fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            flight: None,
            reading: None,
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
        !self.parked() && self.reading.as_ref().is_some_and(|r| !r.ready())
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
    served_lane_rows: Option<usize>,
    end: usize,
    recovery: Option<Snapshot>,
}

impl Pending {
    fn boundary(&self) -> usize {
        if self.cursor < self.split {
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
        let PrefixSession {
            mut model,
            max_rows,
            turn,
            store,
        } = session;
        let cache = model.cache();
        ensure!(
            turn.is_none() && cache.position() == 0 && !cache.poisoned,
            "Flash-1017 cohort requires a cold session"
        );
        ensure!(
            count <= max_rows,
            "Flash-1017 row budget smaller than slot count"
        );
        Ok(Self {
            model,
            max_rows,
            slots: (0..count).map(|_| Slot::default()).collect(),
            clock: 0,
            shelf: Default::default(),
            store,
        })
    }

    fn schedule(&self) -> disk::Schedule {
        disk::Schedule::Inflight {
            rows: self.max_rows,
            slots: self.slots.len(),
        }
    }

    pub(crate) fn persistent(&self) -> bool {
        self.store.is_some()
    }

    pub(crate) fn save_prompt(&mut self, slot: usize) -> Result<()> {
        let schedule = self.schedule();
        if let Some(store) = &mut self.store {
            let cache = self.model.cache_at(slot)?;
            if let Some(turn) = &self.slots[slot].turn {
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
        self.max_rows / self.slots.len()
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
        for &slot in free {
            let cache = self.model.cache_at(slot)?;
            let turn = self.slots[slot].turn.as_ref();
            let key = Key::new(cache, options, pictures);
            let cached = turn
                .and_then(|t| t.probe(cache, input, &key))
                .map_or(0, |(_, position)| position);
            // Do not take over a conversation for less than any slot can load.
            let cached = if cached > self.shelf.depth(input, &key) { cached } else { 0 };
            let idle = std::cmp::Reverse(self.slots[slot].used);
            let rank = (cached, turn.is_none(), idle);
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
        let cache = self.model.cache_at(slot)?;
        ensure!(
            !input.is_empty() && input.len() <= cache.plan().context(),
            "invalid Flash-1017 prompt length"
        );
        ensure!(
            input.iter().all(|&id| id < cache.config.vocab_size),
            "invalid Flash-1017 prompt ID"
        );
        let key = Key::new(cache, options, pictures);
        let state = &mut self.slots[slot];
        self.clock += 1;
        state.used = self.clock;
        let mut previous = state.revoke();
        let memory = match &mut previous {
            Some(turn) => {
                let own = turn.probe(cache, input, &key).map_or(0, |(_, position)| position);
                if own == 0 || own < self.shelf.depth(input, &key) {
                    None
                } else {
                    turn.resume(cache, input, &key)?
                }
            }
            None => None,
        };
        let source = match (memory, &self.store) {
            (None, Some(store)) if previous.as_ref().is_none_or(|turn| turn.key.same_model(&key)) => {
                store.resume(cache, input, &key, schedule)?
            }
            _ => memory,
        };
        // A slot or disk checkpoint is this conversation's own, so it reaches
        // past the opening it shares with others.
        let source = match source {
            None if self.shelf.resume(cache, input, &key)? => Some(PrefixSource::Shared),
            source => source,
        };
        let source = match source {
            Some(hit) => hit,
            None => {
                cache.reset_text_slot()?;
                PrefixSource::Cold
            }
        };
        let cached_tokens = cache.position();
        let served = cache.identity.replay == super::super::identity::ReplayPolicy::CedLastWindow;
        let split = recovery_split(served, input.len(), cached_tokens);
        state.turn = Turn::suspend(previous, source);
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
            served_lane_rows: served.then(|| self.max_rows / self.slots.len()),
            end: input.len(),
            recovery,
        })
    }

    /// Depth of the opening that a prompt which has not started could take.
    fn opening(&self, pending: &Pending, prompt: &Prompt) -> usize {
        if pending.cursor != pending.cached_tokens || prompt.parked() {
            return 0;
        }
        self.shelf.depth(&prompt.tokens, &pending.key)
    }

    /// Tokens left to read, counting an opening published since admission.
    pub(crate) fn uncached(&self, pending: &Pending, prompt: &Prompt) -> usize {
        pending.end - pending.cursor.max(self.opening(pending, prompt))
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
        let state = &self.slots[slot];
        ensure!(
            pending.slot == slot && pending.revision == state.revision,
            "superseded or foreign waiting prompt"
        );
        if self.opening(pending, prompt) <= pending.cursor {
            return Ok(0);
        }
        self.release_encode_scratch();
        // The copy overwrites whatever this slot's older anchors point into.
        self.slots[slot].turn = None;
        pending.recovery = None;
        let cache = self.model.cache_at(slot)?;
        ensure!(
            self.shelf.resume(cache, &prompt.tokens, &pending.key)?,
            "shared prompt opening disappeared"
        );
        let gained = cache.position() - pending.cached_tokens;
        pending.source = PrefixSource::Shared;
        pending.cached_tokens = cache.position();
        pending.cursor = pending.cached_tokens;
        // An opening always leaves a replay window, so the split is ahead.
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
                && pending.revision == self.slots[slot].revision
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
                prompt.reading = Some(self.model.read_prompt(slot, &prompt.tokens[span.clone()])?);
            }
            if prompt.reading() {
                return Ok(Vec::new());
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
        let state = &mut self.slots[slot];
        ensure!(
            pending.slot == slot && pending.revision == state.revision,
            "superseded or foreign Flash-1017 prefill"
        );
        let position = cache.position();
        ensure!(
            !cache.poisoned && position > pending.cursor && position <= pending.boundary(),
            "invalid Flash-1017 prefill progress"
        );
        let opening = matches!(pending.source, PrefixSource::Cold | PrefixSource::Shared);
        if opening && position < pending.split {
            self.shelf.save(cache, &pending.key)?;
        }
        if position == pending.split {
            pending.recovery = Turn::checkpoint(cache, &state.turn)?;
        }
        if position == pending.end {
            Turn::publish(&mut state.turn, cache, pending.key.clone(), pending.recovery.take())?;
        }
        pending.cursor = position;
        Ok(position == pending.end)
    }

    /// A conversation is in use until its answer ends. Another one then
    /// replaces the slot that has been idle longest.
    pub(crate) fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.slots[slot].used = self.clock;
    }

    pub(crate) fn release_encode_scratch(&mut self) {
        self.model.release_encode_scratch();
    }

    pub(crate) fn reset(&mut self, slot: usize) -> Result<()> {
        self.release_encode_scratch();
        let cache = self.model.cache_at(slot)?;
        self.slots[slot].revoke();
        cache.reset_text_slot()
    }
}
