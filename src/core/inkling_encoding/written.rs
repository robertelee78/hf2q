//! A client sends an answer back as text, not as tokens. The model may have
//! spelled it with other tokens than the tokenizer picks, and the renderer
//! sorts the arguments of a call. The conversation in memory would then no
//! longer match its own prompt. So the tokens of an answer are remembered by
//! all tokens before them and by what they say. A call says the same when its
//! JSON is equal, in any order. Any other text, before or in a piece, does not
//! find them, and the renderer decides.
use super::{json, InklingTokenizer, ASSISTANT, CALL, ORDINARY, SYSTEM, TEXT, THINK, TOOL, USER};
use anyhow::Result;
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
    fn key(&mut self, before: &[u32], says: &[u8]) -> Key {
        self.hash.update(bytemuck::cast_slice(&before[self.end..]));
        self.end = before.len();
        Sha256::new()
            .chain_update(self.hash.clone().finalize())
            .chain_update(says)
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

    /// The tokens an answer used for `data`, after the tokens `before`.
    pub(super) fn find(
        &self,
        state: &mut Before,
        before: &[u32],
        kind: u32,
        data: &str,
    ) -> Result<Option<Arc<[u32]>>> {
        if self.pieces().ids.is_empty() {
            return Ok(None);
        }
        let key = state.key(before, says(kind, data)?.as_bytes());
        Ok(self.pieces().ids.get(&key).cloned())
    }

    /// `piece` is None if the renderer writes the same tokens by itself.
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

fn says(kind: u32, data: &str) -> Result<String> {
    match kind {
        CALL => json::meaning(serde_json::from_str(data)?),
        _ => Ok(data.to_owned()),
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
            // Bytes that are no text, or a call that is no JSON, cannot return.
            let Some(text) = self.decode_bytes(piece).ok().map(String::from_utf8) else {
                continue;
            };
            let (Ok(text), false) = (text, piece.is_empty()) else {
                continue;
            };
            let Ok(says) = says(kind, &text) else {
                continue;
            };
            let rendered = match kind {
                CALL => super::render::again(&text),
                _ => Ok(text),
            };
            let same = rendered
                .and_then(|text| self.ordinary(&text))
                .is_ok_and(|ids| ids == piece);
            let key = state.key(&ids[..start], says.as_bytes());
            self.written.keep(key, (!same).then_some(piece));
        }
    }
}
