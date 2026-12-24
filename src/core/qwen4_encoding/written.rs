//! A sampled answer sometimes spells a text with other tokens than the
//! tokenizer picks for it. A client sends the text back, not the tokens, and
//! the conversation in memory would no longer match its own prompt. So the
//! tokens of an answer are remembered by what stands before them and by their
//! text, and the prompt gets those tokens again. Any other text, before them or
//! in them, does not find them.
use super::{Qwen4Tokenizer, BASE, CALL, END_THINK, THINK};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, PoisonError},
};

/// Tokens to remember, 16 MB. The oldest pieces go first.
const MOST: usize = 4 << 20;

type Key = [u8; 32];

/// The tokens before a piece, hashed as they come.
#[derive(Default)]
pub(super) struct Before {
    hash: Sha256,
    end: usize,
}

impl Before {
    /// For the piece that starts at `start` and reads `text`.
    fn key(&mut self, ids: &[u32], start: usize, text: &[u8]) -> Key {
        self.hash.update(bytemuck::cast_slice(&ids[self.end..start]));
        self.end = start;
        let before = self.hash.clone().finalize();
        Sha256::new().chain_update(before).chain_update(text).finalize().into()
    }
}

#[derive(Default)]
struct Pieces {
    ids: HashMap<Key, Arc<[u32]>>,
    order: VecDeque<Key>,
    tokens: usize,
}

#[derive(Default)]
pub(crate) struct Written(Mutex<Pieces>);

impl Written {
    /// Remember the reasoning, the texts and the calls of the answers in the
    /// conversation `ids` that start at `from` or later.
    pub(crate) fn learn(&self, tok: &Qwen4Tokenizer, ids: &[u32], from: usize) {
        let mut before = Before::default();
        for start in from.max(1)..ids.len() {
            if !matches!(ids[start - 1], THINK | END_THINK | CALL) {
                continue;
            }
            let rest = &ids[start..];
            let end = rest.iter().position(|&id| id >= BASE).unwrap_or(rest.len());
            let piece = &rest[..end];
            let Ok(text) = tok.decode_bytes(piece) else { continue };
            if !piece.is_empty() {
                self.keep(before.key(ids, start, &text), piece);
            }
        }
    }

    fn keep(&self, key: Key, piece: &[u32]) {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.tokens += piece.len();
        match all.ids.insert(key, piece.into()) {
            Some(old) => all.tokens -= old.len(),
            None => all.order.push_back(key),
        }
        while all.tokens > MOST {
            let Some(old) = all.order.pop_front() else { break };
            if let Some(old) = all.ids.remove(&old) {
                all.tokens -= old.len();
            }
        }
    }

    /// The tokens that an answer used for the piece at the end of `ids`.
    pub(super) fn find(
        &self,
        tok: &Qwen4Tokenizer,
        before: &mut Before,
        ids: &[u32],
        start: usize,
    ) -> Option<Arc<[u32]>> {
        let piece = &ids[start..];
        if piece.is_empty() || piece.iter().any(|&id| id >= BASE) {
            return None;
        }
        let key = before.key(ids, start, &tok.decode_bytes(piece).ok()?);
        self.0.lock().unwrap_or_else(PoisonError::into_inner).ids.get(&key).cloned()
    }
}
