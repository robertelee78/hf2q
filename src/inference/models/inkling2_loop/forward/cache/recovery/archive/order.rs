//! What the byte limit removes first. A conversation leaves a state at the end
//! of every request. The older ones only save time after an edit, so they go
//! before anything that a quiet conversation needs to continue.
use super::*;

/// States just before the newest one, for a cancelled or changed message.
const MARKS: usize = 2;

/// The tokens of a file that this model wrote. Relations between files are a
/// matter of order only; `load` authenticates what it reads.
pub(super) struct Kept {
    session: Vec<u8>,
    ids: Vec<u8>,
    images: usize,
    binding: Option<Hash>,
}

impl Kept {
    fn new(session: &[u8], ids: Vec<u8>, binding: Option<Hash>) -> Self {
        let image = crate::core::inkling_encoding::IMAGE.to_le_bytes();
        Self {
            session: session.to_vec(),
            images: ids.chunks_exact(4).filter(|id| **id == image).count(),
            ids,
            binding,
        }
    }

    pub(super) fn of(frame: &Frame<'_>) -> Self {
        let ids = bytemuck::cast_slice(frame.ids).to_vec();
        Self::new(frame.session.bytes(), ids, frame.binding)
    }

    /// None for a file of another model, context size or GLP vector.
    pub(super) fn read(
        file: &File,
        bytes: u64,
        t: &Target<'_>,
        identity: &[u8],
        capacity: usize,
    ) -> Option<Self> {
        use std::os::unix::fs::FileExt;
        let read = |at: usize, len: usize| {
            let mut buf = vec![0; len];
            file.read_exact_at(&mut buf, at as u64).ok()?;
            Some(buf)
        };
        let header = read(0, 16 + identity.len() + TAG)?;
        let n = u64::from_le_bytes(header[8..16].try_into().ok()?);
        let n = usize::try_from(n).ok().filter(|&n| n <= capacity)?;
        let (known, session) = header[16..].split_at(identity.len());
        if header[..8] != *MAGIC || known != identity {
            return None;
        }
        let anonymous = Namespace::Anonymous.bytes();
        let session = if session.starts_with(anonymous) {
            anonymous
        } else {
            session
        };
        let layout = Layout::at(t, n).ok()?;
        let at = 16 + identity.len() + session.len() + TAG;
        let plain = (at + 4 * n + layout.bytes + layout.journal + TAG) as u64;
        let binding = match bytes.checked_sub(plain)? {
            0 => None,
            32 => Some(read(at, TAG)?.try_into().ok()?),
            _ => return None,
        };
        let ids = read(at + binding.map_or(0, |_| TAG), 4 * n)?;
        Some(Self::new(session, ids, binding))
    }

    /// The same conversation at a later point. Files with a different number
    /// of images cannot be compared by their pictures, only by their tokens.
    fn continues(&self, older: &Self) -> bool {
        self.session == older.session
            && self.ids.len() > older.ids.len()
            && self.ids.starts_with(&older.ids)
            && (self.images != older.images || self.binding == older.binding)
    }
}

/// For every file: 0 may go first, then 1. 2 is the newest state of its
/// conversation and goes last. `new` is the state about to be written.
pub(super) fn ranks(files: &[Option<Kept>], new: &Kept) -> Vec<u8> {
    let all: Vec<_> = files
        .iter()
        .map(Option::as_ref)
        .chain([Some(new)])
        .collect();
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
            0 => 2,
            n if n <= MARKS || first[i] => 1,
            _ => 0,
        })
        .collect()
}
