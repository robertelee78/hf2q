//! Cooperative E5 prefill. Only a completed prompt installs a reusable turn;
//! a pending request owns its recovery point until then, not a token ledger.

use std::ops::Range;

use crate::inference::models::deepseek4::flash1017::ImageSpan;

use anyhow::{ensure, Context, Result};

use super::{
    EncodeOptions, Flash1017, Key, MlxBuffer, PrefixSession, PrefixSource, Snapshot, Turn,
    HEADER_TAIL,
};

#[cfg(test)]
mod tests;

pub(crate) struct Cohort {
    model: Flash1017,
    max_rows: usize,
    slots: Vec<Slot>,
}

#[derive(Default)]
struct Slot {
    revision: u64,
    turn: Option<Turn>,
}

impl Slot {
    // A cancelled request must not publish after this slot has been reassigned.
    fn revoke(&mut self) -> Option<Turn> {
        self.revision += 1;
        self.turn.take()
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

    pub(crate) fn next(&self, budget: usize) -> Range<usize> {
        self.cursor..self.cursor.saturating_add(budget).min(self.boundary())
    }
}

impl Cohort {
    pub(crate) fn new(session: PrefixSession) -> Result<Self> {
        let count = session.slot_count();
        let PrefixSession {
            mut model,
            max_rows,
            turn,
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
        })
    }

    pub(crate) fn committed_tokens(&mut self, slot: usize) -> Result<&[u32]> {
        Ok(self.model.cache_at(slot)?.committed_tokens())
    }

    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Rank usable E5 anchors, not arbitrary common prefixes. On a cold miss
    /// prefer an empty slot, otherwise preserve the scheduler's tie order.
    pub(crate) fn best_slot(
        &mut self,
        free: &[usize],
        input: &[u32],
        options: &EncodeOptions,
        vision: Option<[u8; 32]>,
    ) -> Result<usize> {
        let mut best = None;
        for &slot in free {
            let cache = self.model.cache_at(slot)?;
            let turn = self.slots[slot].turn.as_ref();
            let key = Key { vision, ..Key::new(cache, options) };
            let cached = match turn.and_then(|t| t.probe(cache, input, key)) {
                Some((_, Some(anchor))) => anchor.position,
                Some((_, None)) => cache.position(),
                None => 0,
            };
            let rank = (cached, turn.is_none());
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
        vision: Option<[u8; 32]>,
    ) -> Result<Pending> {
        let cache = self.model.cache_at(slot)?;
        ensure!(
            !input.is_empty() && input.len() <= cache.plan().context(),
            "invalid Flash-1017 prompt length"
        );
        ensure!(
            input.iter().all(|&id| id < cache.config.vocab_size),
            "invalid Flash-1017 prompt ID"
        );
        let key = Key { vision, ..Key::new(cache, options) };
        let state = &mut self.slots[slot];
        let previous = state.revoke();
        let memory = match &previous {
            Some(turn) => turn.resume(cache, input, key)?,
            None => None,
        };
        let source = match memory {
            Some(hit) => hit,
            None => {
                cache.reset_text_slot()?;
                PrefixSource::Cold
            }
        };
        let cached_tokens = cache.position();
        let split = input.len().saturating_sub(HEADER_TAIL).max(cached_tokens);
        // A short continuation starts at its recovery boundary. Keep an
        // already restored snapshot rather than copying its windows again.
        let recovery = if split == cached_tokens && split > 0 {
            match previous {
                Some(turn) if source == PrefixSource::Recovery => turn.recovery,
                Some(turn) if turn.prompt.position == split => Some(turn.prompt),
                _ => Some(cache.snapshot()?),
            }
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
            end: input.len(),
            recovery,
        })
    }

    pub(crate) fn forward(&mut self, lanes: &[(usize, &[u32])]) -> Result<Vec<MlxBuffer>> {
        self.model.forward_batch(lanes)
    }

    pub(crate) fn forward_vision(
        &mut self,
        lanes: &[(usize, &[u32], &[ImageSpan])],
    ) -> Result<Vec<MlxBuffer>> {
        self.model.forward_batch_vision(lanes)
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
        if position == pending.split {
            pending.recovery = Some(cache.snapshot()?);
        }
        if position == pending.end {
            state.turn = Some(Turn {
                key: pending.key,
                prompt: cache.snapshot()?,
                recovery: pending.recovery.take(),
            });
        }
        pending.cursor = position;
        Ok(position == pending.end)
    }

    pub(crate) fn reset(&mut self, slot: usize) -> Result<()> {
        let cache = self.model.cache_at(slot)?;
        self.slots[slot].revoke();
        cache.reset_text_slot()
    }
}
