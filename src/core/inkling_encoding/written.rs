//! A client sends an answer back as text, not as tokens. The model may have
//! spelled it with other tokens than the tokenizer picks, and the conversation
//! in memory would no longer match its own prompt. So the tokens of an answer
//! are remembered by all tokens before them and by their text. Any other text,
//! before or in a piece, does not find them, and the tokenizer decides.
use super::{InklingTokenizer, ASSISTANT, CALL, ORDINARY, SYSTEM, TEXT, THINK, TOOL, USER};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

/// Bytes to remember. The oldest pieces go first.
const MOST: usize = 16 << 20;
/// What a piece takes besides its tokens.
const ENTRY: usize = 256;

type Key = [u8; 32];

/// The tokens before a piece, hashed as they come.
#[derive(Default)]
pub(super) struct Before {
    hash: Sha256,
    end: usize,
}

impl Before {
    fn key(&mut self, before: &[u32], text: &str) -> Key {
        self.hash.update(bytemuck::cast_slice(&before[self.end..]));
        self.end = before.len();
        Sha256::new()
            .chain_update(self.hash.clone().finalize())
            .chain_update(text)
            .finalize()
            .into()
    }
}

#[derive(Default)]
struct Pieces {
    ids: HashMap<Key, Arc<[u32]>>,
    order: VecDeque<Key>,
    bytes: usize,
}

#[derive(Default)]
pub(super) struct Written(Mutex<Pieces>);

impl Written {
    fn pieces(&self) -> MutexGuard<'_, Pieces> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The tokens an answer used for `text`, after the tokens `before`.
    pub(super) fn find(
        &self,
        state: &mut Before,
        before: &[u32],
        text: &str,
    ) -> Option<Arc<[u32]>> {
        if self.pieces().ids.is_empty() {
            return None;
        }
        let key = state.key(before, text);
        self.pieces().ids.get(&key).cloned()
    }

    /// `piece` is None if the tokenizer writes the same tokens by itself.
    fn keep(&self, key: Key, piece: Option<&[u32]>) {
        let size = |piece: &[u32]| ENTRY + size_of_val(piece);
        let mut all = self.pieces();
        if let Some(old) = all.ids.remove(&key) {
            all.bytes -= size(&old);
            all.order.retain(|k| *k != key);
        }
        let Some(piece) = piece else { return };
        all.bytes += size(piece);
        all.ids.insert(key, piece.into());
        all.order.push_back(key);
        while all.bytes > MOST {
            let Some(key) = all.order.pop_front() else {
                break;
            };
            if let Some(old) = all.ids.remove(&key) {
                all.bytes -= size(&old);
            }
        }
    }
}

impl InklingTokenizer {
    /// Remember the answers in `ids` that start at `from` or later.
    pub(crate) fn learn(&self, ids: &[u32], from: usize) {
        let mut state = Before::default();
        let mut role = 0;
        for start in 1..=ids.len() {
            let kind = ids[start - 1];
            if matches!(kind, USER | ASSISTANT | SYSTEM | TOOL) {
                role = kind;
            }
            if start < from || role != ASSISTANT || !matches!(kind, THINK | TEXT | CALL) {
                continue;
            }
            let rest = &ids[start..];
            let end = rest.iter().position(|&id| id >= ORDINARY);
            let piece = &rest[..end.unwrap_or(rest.len())];
            // Bytes that are no text cannot come back.
            let Some(Ok(text)) = self.decode_bytes(piece).ok().map(String::from_utf8) else {
                continue;
            };
            let same = self.ordinary(&text).is_ok_and(|ids| ids == piece);
            let key = state.key(&ids[..start], &text);
            self.written.keep(key, (!same).then_some(piece));
        }
    }
}
