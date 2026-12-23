//! Prompt openings shared by *different* conversations.
//!
//! Coding clients start every conversation with the same long system prompt.
//! A slot's anchors die with its conversation, so keep complete copies of the
//! state at the first prefill boundaries of a cold prompt. Restoring one
//! resumes the cold schedule at the same cursor, so chunk widths do not change.
use super::super::{Cache, Progress};
use super::{Key, WINDOW_REPLAY};
use anyhow::{ensure, Result};

/// Openings are client boilerplate. Later boundaries belong to one document.
const DEEPEST: usize = 40_960;
const SHALLOWEST: usize = 4096;
const ENTRIES: usize = 16;
/// Charged by model admission. The oldest openings make room for new ones.
pub(crate) const BUDGET: usize = 1 << 30;

struct Opening {
    key: Key,
    tokens: Vec<u32>,
    progress: Progress,
    bytes: Vec<u8>,
    used: u64,
}

#[derive(Default)]
pub(super) struct Shelf {
    entries: Vec<Opening>,
    clock: u64,
}

impl Shelf {
    /// Space one prompt's copies by a quarter of their depth. Narrow chunks
    /// then leave at most eight, and cannot evict every other opening.
    pub(super) fn save(&mut self, cache: &Cache, key: &Key) -> Result<()> {
        let position = cache.position();
        if !key.pictures.before(position).is_empty()
            || cache.poisoned || !(SHALLOWEST..=DEEPEST).contains(&position) {
            return Ok(());
        }
        self.clock += 1;
        let tokens = cache.committed_tokens();
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.key.same_model(key) && e.tokens == tokens)
        {
            entry.used = self.clock;
            return Ok(());
        }
        let previous = self
            .entries
            .iter()
            .filter(|e| e.key.same_model(key) && tokens.starts_with(&e.tokens))
            .map(|e| e.tokens.len())
            .max();
        if previous.is_some_and(|n| position - n < position / 4) {
            return Ok(());
        }
        let mut total = 0;
        cache.plan().sections(position, true, |_, size| {
            total += size;
            Ok(())
        })?;
        if total > BUDGET {
            return Ok(());
        }
        while self.entries.len() == ENTRIES
            || self.entries.iter().map(|e| e.bytes.len()).sum::<usize>() + total > BUDGET
        {
            let oldest = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used);
            self.entries.swap_remove(oldest.expect("over budget"));
        }
        let mut bytes = Vec::new();
        // An opening is optional. Never fail the prompt that produced it.
        if bytes.try_reserve_exact(total).is_err() {
            return Ok(());
        }
        cache.storage.sections(position, true, |_, data| {
            bytes.extend_from_slice(data);
            Ok(())
        })?;
        tracing::debug!(position, bytes = total, "Flash-1017 shared prompt opening saved");
        self.entries.push(Opening {
            key: key.clone(),
            tokens: tokens.to_vec(),
            progress: cache.progress(),
            bytes,
            used: self.clock,
        });
        Ok(())
    }

    fn find(&self, input: &[u32], key: &Key) -> Option<usize> {
        (0..self.entries.len())
            .filter(|&i| {
                let e = &self.entries[i];
                e.key.same_model(key)
                    // An opening holds text only.
                    && key.pictures.before(e.tokens.len()).is_empty()
                    && input.len().saturating_sub(e.tokens.len()) > WINDOW_REPLAY
                    && input.starts_with(&e.tokens)
            })
            .max_by_key(|&i| self.entries[i].tokens.len())
    }

    /// Tokens that [`Self::resume`] would restore.
    pub(super) fn depth(&self, input: &[u32], key: &Key) -> usize {
        self.find(input, key).map_or(0, |i| self.entries[i].tokens.len())
    }

    /// Install the longest opening of `input`, leaving a complete replay
    /// window to run. Returns false without touching the slot on a miss.
    pub(super) fn resume(&mut self, cache: &mut Cache, input: &[u32], key: &Key) -> Result<bool> {
        let Some(hit) = self.find(input, key) else {
            return Ok(false);
        };
        let entry = &mut self.entries[hit];
        self.clock += 1;
        entry.used = self.clock;
        cache.poisoned = true;
        cache.anchors.clear();
        let mut bytes = entry.bytes.as_slice();
        cache.storage.sections_mut(entry.tokens.len(), true, |_, dst| {
            ensure!(dst.len() <= bytes.len(), "shared prompt opening changed shape");
            let (src, rest) = bytes.split_at(dst.len());
            dst.copy_from_slice(src);
            bytes = rest;
            Ok(())
        })?;
        ensure!(bytes.is_empty(), "shared prompt opening changed shape");
        cache.tokens.clear();
        cache.tokens.extend_from_slice(&entry.tokens);
        cache.images.clear();
        cache.images.resize(entry.tokens.len(), false);
        cache.restore_history()?;
        cache.progress = entry.progress;
        cache.poisoned = false;
        Ok(true)
    }
}
