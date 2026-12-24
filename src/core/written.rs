//! A sampled answer sometimes spells a text with other tokens than the
//! tokenizer picks for it. A client sends the text back, not the tokens, and
//! the conversation in memory would no longer match its own prompt. So the
//! tokens of an answer are remembered by what stands before them and by their
//! text, and the prompt gets those tokens again. Any other text, before them or
//! in them, does not find them.
use anyhow::Result;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, PoisonError},
};

/// Bytes to remember. The oldest pieces go first. The tables keep the size that
/// their most entries needed, so the worst case is below twice as much.
const MOST: usize = 16 << 20;
/// What a piece takes besides its tokens: its key twice, with the free
/// room of the two tables, and the head of its own allocation.
const ENTRY: usize = 256;

type Key = [u8; 32];

/// How a model spells text.
pub(crate) trait Spelling {
    /// Tokens from here on are controls, not text.
    const CONTROLS: u32;
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>>;
}

/// The rows before a piece, hashed as they come. A row of a picture counts by
/// its part of the picture's digest, any other by its token.
#[derive(Default)]
pub(crate) struct Before {
    hash: Sha256,
    pub end: usize,
}

impl Before {
    /// For a piece that reads `text`, after `rows` more.
    fn key(&mut self, rows: &[u32], text: &[u8]) -> Key {
        self.hash.update(bytemuck::cast_slice(rows));
        self.end += rows.len();
        let before = self.hash.clone().finalize();
        Sha256::new().chain_update(before).chain_update(text).finalize().into()
    }
}

#[derive(Default)]
struct Pieces {
    ids: HashMap<Key, Arc<[u32]>>,
    order: VecDeque<Key>,
    bytes: usize,
}

#[derive(Default)]
pub(crate) struct Written(Mutex<Pieces>);

impl Written {
    pub(crate) fn clear(&self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Pieces::default();
    }

    /// Remember the pieces of a conversation that start at `from` or later.
    /// `opens` gets the tokens in order and says whether an answer's piece
    /// follows. `rows` as in `Before`.
    pub(crate) fn learn<T: Spelling>(
        &self,
        tok: &T,
        mut opens: impl FnMut(u32) -> bool,
        ids: &[u32],
        rows: &[u32],
        from: usize,
    ) {
        let mut before = Before::default();
        for start in from.max(1)..ids.len() {
            if !opens(ids[start - 1]) {
                continue;
            }
            let rest = &ids[start..];
            let end = rest.iter().position(|&id| id >= T::CONTROLS).unwrap_or(rest.len());
            let piece = &rest[..end];
            let Ok(text) = tok.decode(piece) else { continue };
            if !piece.is_empty() {
                self.keep(before.key(&rows[before.end..start], &text), piece);
            }
        }
    }

    fn keep(&self, key: Key, piece: &[u32]) {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = |piece: &[u32]| ENTRY + size_of_val(piece);
        all.bytes += bytes(piece);
        match all.ids.insert(key, piece.into()) {
            Some(old) => all.bytes -= bytes(&old),
            None => all.order.push_back(key),
        }
        while all.bytes > MOST {
            let Some(old) = all.order.pop_front() else { break };
            if let Some(old) = all.ids.remove(&old) {
                all.bytes -= bytes(&old);
            }
        }
    }

    /// The tokens that an answer used for `piece`, after `rows` more.
    pub(crate) fn find<T: Spelling>(
        &self,
        tok: &T,
        before: &mut Before,
        rows: &[u32],
        piece: &[u32],
    ) -> Option<Arc<[u32]>> {
        if piece.is_empty() || piece.iter().any(|&id| id >= T::CONTROLS) {
            return None;
        }
        let key = before.key(rows, &tok.decode(piece).ok()?);
        self.0.lock().unwrap_or_else(PoisonError::into_inner).ids.get(&key).cloned()
    }
}
