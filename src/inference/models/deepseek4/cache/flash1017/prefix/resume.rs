//! What earlier conversations leave behind, and which part of it the next
//! prompt continues from. One slot and several use the same rule.
use std::path::Path;
use std::sync::Arc;

use super::super::storage::points::Opening;
use super::*;

/// A side request with another system prompt must not cost the usual opening.
pub(crate) const OPENINGS: usize = 2;

#[derive(Default)]
pub(super) struct Slot {
    pub(super) revision: u64,
    pub(super) used: u64,
    pub(super) turn: Option<Turn>,
    /// The prompt that this slot's restore points belong to.
    key: Option<Key>,
}

impl Slot {
    // A cancelled request must not publish after this slot has been reassigned.
    pub(super) fn revoke(&mut self) -> Option<Turn> {
        self.revision += 1;
        self.turn.take()
    }
}

pub(super) struct Conversations {
    pub(super) slots: Vec<Slot>,
    /// Openings of replaced conversations, for when no slot holds them now.
    openings: Vec<(Key, Arc<Opening>)>,
    pub(super) store: Option<disk::Store>,
    /// Conversations whose slot another one took.
    pub(super) spill: spill::Spill,
    /// All restore points fit beside the model, and so do openings.
    pub(super) roomy: bool,
}

pub(super) fn copy_point(
    model: &mut Flash1017,
    from: usize,
    saved: Option<Arc<Opening>>,
    to: usize,
    position: usize,
) -> Result<()> {
    if let Some(opening) = saved {
        return model.cache_at(to)?.adopt(&opening, position);
    }
    let (from, to) = model.cache_pair(from, to)?;
    to.copy_point(from, position)
}

impl Conversations {
    pub(super) fn new() -> Self {
        Self { slots: vec![Slot::default()], openings: Vec::new(), store: None, spill: Default::default(), roomy: false }
    }

    /// Drop everything that is in memory. Saved files stay.
    pub(super) fn forget(&mut self) {
        self.slots.iter_mut().for_each(|slot| (slot.turn, slot.key) = (None, None));
        self.openings.clear();
        self.spill.clear();
    }

    /// Bring `slot` to the deepest state that `input` can continue from, or
    /// empty it. The slot's turn is then only a rollback anchor.
    pub(super) fn resume(
        &mut self,
        model: &mut Flash1017,
        slot: usize,
        input: &[u32],
        key: &Key,
        schedule: disk::Schedule,
        file: Option<&Path>,
    ) -> Result<PrefixSource> {
        let (from, mut shared) = self.deepest_point(model, input, key, Some(slot));
        let mut previous = self.slots[slot].revoke();
        let cache = model.cache_at(slot)?;
        let memory = match &mut previous {
            Some(turn) => {
                let own = turn.probe(cache, input, key).map_or(0, |(_, position)| position);
                if own == 0 || own < shared {
                    None
                } else {
                    turn.resume(cache, input, key)?
                }
            }
            None => None,
        };
        // The slot's own opening may take the place of the saved one.
        let saved = self.saved(from);
        // A rewind also drops what lies between the shared point and its end.
        let replaced = shared == 0 || from != slot || cache.opening_depth() > shared;
        let mut spilled = None;
        if memory.is_none() {
            // Take it out first: the copy made here must not push it out.
            spilled = self.spill.take(input, key, schedule, shared);
            if let Some(turn) = &previous {
                // A changed prompt continues in place. Do not copy it all for a
                // few tokens that are read again in about the same time.
                let end = turn.prompt.position;
                let left = if from == slot { shared.min(end) } else { 0 };
                if end - left > end / 64 {
                    self.spill.save(cache, turn, schedule, spilled.as_ref());
                }
            }
            if replaced && self.roomy {
                self.save_opening(model, slot)?;
            }
        }
        let depth = spilled.as_ref().map_or(shared, |found| found.depth);
        let cache = model.cache_at(slot)?;
        let disk_allowed = previous.as_ref().is_none_or(|turn| turn.key.same_model(key));
        let source = match (memory, file, &self.store) {
            (None, Some(path), _) if disk_allowed => {
                disk::resume(cache, path, input, key, schedule, None)?
            }
            (None, None, Some(store)) if disk_allowed => {
                store.resume(cache, input, key, schedule, depth)?
            }
            _ => memory,
        };
        let source = match (source, spilled) {
            (None, Some(found)) => {
                match found.install(cache, input, key, schedule) {
                    Ok(true) => {
                        self.spill.put(found);
                        Some(PrefixSource::Spilled)
                    }
                    Ok(false) => None,
                    Err(error) => {
                        tracing::warn!(%error, "kept conversation is damaged and is read again");
                        cache.reset_text_slot()?;
                        shared = 0;
                        None
                    }
                }
            }
            (source, found) => {
                found.into_iter().for_each(|found| self.spill.put(found));
                source
            }
        };
        let source = match source {
            Some(hit) => hit,
            None if shared > 0 && from == slot => {
                let kept = previous.take().map_or(Vec::new(), |turn| turn.kept);
                previous = Some(Turn::rewind(cache, key.clone(), kept, shared)?);
                PrefixSource::Point
            }
            None if shared > 0 => {
                copy_point(model, from, saved, slot, shared)?;
                PrefixSource::Shared
            }
            None => {
                cache.reset_text_slot()?;
                PrefixSource::Cold
            }
        };
        self.slots[slot].turn = Turn::suspend(previous, source);
        self.slots[slot].key = Some(key.clone());
        Ok(source)
    }

    /// Keep the opening of a conversation that is about to be replaced.
    fn save_opening(&mut self, model: &mut Flash1017, slot: usize) -> Result<()> {
        let Some(key) = self.slots[slot].key.take() else {
            return Ok(());
        };
        if let Some(opening) = model.cache_at(slot)?.own_opening()? {
            self.openings.retain(|(k, old)| !(k.same_model(&key) && old.same_start(&opening)));
            if self.openings.len() == OPENINGS {
                self.openings.remove(0);
            }
            self.openings.push((key, Arc::new(opening)));
        }
        Ok(())
    }

    /// The saved opening that [`Self::deepest_point`] found, if it is one.
    pub(super) fn saved(&self, from: usize) -> Option<Arc<Opening>> {
        let index = from.checked_sub(self.slots.len())?;
        self.openings.get(index).map(|(_, opening)| opening.clone())
    }

    /// The slot with the deepest restore point for `input`, and its depth.
    /// Saved openings count on after the last slot.
    /// Of equal points, the one already in slot `own` needs no copy.
    pub(super) fn deepest_point(
        &self,
        model: &Flash1017,
        input: &[u32],
        key: &Key,
        own: Option<usize>,
    ) -> (usize, usize) {
        let mut best = (0, 0);
        let live = model.caches().zip(&self.slots);
        let live = live.map(|(cache, slot)| (slot.key.as_ref(), cache.point_depth(input)));
        let saved = self.openings.iter().map(|(key, o)| (Some(key), o.point_depth(input)));
        for (slot, (old, depth)) in live.chain(saved).enumerate() {
            let Some(old) = old.filter(|old| old.same_model(key)) else {
                continue;
            };
            if (depth > best.1 || (depth == best.1 && own == Some(slot)))
                && old.pictures.same_before(&key.pictures, depth)
            {
                best = (slot, depth);
            }
        }
        best
    }
}
