//! What the byte limit removes first. A conversation leaves a state at the end
//! of every request. The older ones only save time after an edit, so they go
//! before anything that a quiet conversation needs to continue.
use super::*;

/// States just before the newest one, for a cancelled or changed message.
const MARKS: usize = 2;
/// The rank of the newest state of a conversation.
pub(super) const NEWEST: u8 = 3;

/// The conversation of a file, whichever model or GLP vector wrote it. This
/// is a matter of order only; `load` authenticates what it reads.
pub(super) struct Kept {
    /// The model's identity, then the session.
    owner: Vec<u8>,
    ids: Vec<u8>,
    images: usize,
    binding: Option<Hash>,
}

impl Kept {
    fn new(owner: Vec<u8>, ids: Vec<u8>, binding: Option<Hash>) -> Self {
        let image = crate::core::inkling_encoding::IMAGE.to_le_bytes();
        Self {
            owner,
            images: ids.chunks_exact(4).filter(|id| **id == image).count(),
            ids,
            binding,
        }
    }

    pub(super) fn of(frame: &Frame<'_>) -> Self {
        let owner = [frame.identity, frame.session.bytes()].concat();
        let ids = bytemuck::cast_slice(frame.ids).to_vec();
        Self::new(owner, ids, frame.binding)
    }

    /// None for a damaged file.
    pub(super) fn read(file: &File, bytes: u64) -> Option<Self> {
        use std::os::unix::fs::FileExt;
        let read = |at: usize, len: usize| {
            let end = at.checked_add(len)?;
            if end as u64 > bytes {
                return None;
            }
            let mut buf = vec![0; len];
            file.read_exact_at(&mut buf, at as u64).ok()?;
            Some(buf)
        };
        let header = read(0, 16)?;
        let n = usize::try_from(u64::from_le_bytes(header[8..].try_into().ok()?)).ok()?;
        if header[..8] != *MAGIC || n == 0 {
            return None;
        }
        // The identity is one JSON object; the session follows it.
        let start = read(
            16,
            usize::try_from(bytes).ok()?.checked_sub(16)?.min(1 << 14),
        )?;
        let mut json = serde_json::Deserializer::from_slice(&start).into_iter();
        json.next()?.ok().map(|_: serde::de::IgnoredAny| ())?;
        let identity = json.byte_offset();
        let anonymous = Namespace::Anonymous.bytes();
        let named = !start[identity..].starts_with(anonymous);
        let session = if named { TAG } else { anonymous.len() };
        let owner = start.get(..identity + session)?.to_vec();
        // Only a conversation with images has a digest of them before its
        // IDs. No digest looks like a list of IDs.
        let at = 16 + owner.len() + TAG;
        let head = read(at, TAG.min(n.checked_mul(4)?))?;
        let plain = head
            .chunks_exact(4)
            .all(|id| u32::from_le_bytes([id[0], id[1], id[2], id[3]]) < VOCAB as u32);
        let binding = match plain {
            true => None,
            false => Some(read(at, TAG)?.try_into().ok()?),
        };
        let ids = read(at + if plain { 0 } else { TAG }, n.checked_mul(4)?)?;
        Some(Self::new(owner, ids, binding))
    }

    /// The tokens, if the model of `identity` wrote them.
    pub(super) fn tokens(&self, identity: &[u8]) -> Option<Vec<u32>> {
        let id = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        self.owner
            .starts_with(identity)
            .then(|| self.ids.chunks_exact(4).map(id).collect())
    }

    /// The same conversation at a later point. Files with a different number
    /// of images cannot be compared by their pictures, only by their tokens.
    fn continues(&self, older: &Self) -> bool {
        self.owner == older.owner
            && self.ids.len() > older.ids.len()
            && self.ids.starts_with(&older.ids)
            && (self.images != older.images || self.binding == older.binding)
    }
}

/// For every file, lowest first: 0 is damaged, 1 an older state, 2 the first
/// state or a mark. 3 is the newest state of its conversation. `new` is the
/// state about to be written.
pub(super) fn ranks(files: &[Option<Kept>], new: Option<&Kept>) -> Vec<u8> {
    let all: Vec<_> = files.iter().map(Option::as_ref).chain([new]).collect();
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(all[i].map_or(0, |k| k.ids.len())));
    // How many states of the same conversation follow each one.
    let mut later = vec![0usize; all.len()];
    let mut first = vec![true; all.len()];
    for (at, &i) in order.iter().enumerate() {
        let Some(older) = all[i] else { continue };
        for &j in &order[..at] {
            if all[j].is_some_and(|k| k.continues(older)) {
                later[i] = later[i].max(later[j] + 1);
                first[j] = false;
            }
        }
    }
    (0..files.len())
        .map(|i| match later[i] {
            _ if files[i].is_none() => 0,
            0 => NEWEST,
            n if n <= MARKS || first[i] => 2,
            _ => 1,
        })
        .collect()
}
