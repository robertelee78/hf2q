//! PATCH is an address, not an input token. Keep one compact binding per
//! image, never the projected rows.
use super::{trail::STEP, *};
use crate::core::inkling_encoding::END;

#[derive(Eq, PartialEq)]
pub(super) struct Stamp {
    pub(super) start: usize,
    pub(super) end: usize,
    binding: Hash,
    // Chain immediately before END. All resumable boundaries are outside
    // the soft span, so replaying its individual row hashes is unnecessary.
    after: Hash,
}

impl ImageSpan {
    fn binding(&self) -> Hash {
        Sha256::new()
            .chain_update(b"inkling2_loop/image-span/v2\0")
            .chain_update(self.start.to_le_bytes())
            .chain_update(self.tokens.to_le_bytes())
            .chain_update(self.digest)
            .finalize()
            .into()
    }
}

impl Stamp {
    /// Whether `position` is after the image's first row but not after its END.
    pub(super) fn cuts(&self, position: usize) -> bool {
        self.start < position && position <= self.end
    }

    pub(super) fn matches(&self, span: &ImageSpan) -> bool {
        self.start == span.start && self.binding == span.binding()
    }
}

/// Validate the whole request before displacing a lane. Independently derive
/// the exact chain that Target must publish, including on a live/disk hit.
pub(super) fn prepare(
    origin: Hash,
    ids: &[u32],
    spans: &[ImageSpan],
    retain: bool,
) -> Result<(Hash, Vec<Stamp>)> {
    ensure!(spans.len() <= ids.len() / 3, "too many Inkling images");
    let mut media = Vec::new();
    if retain {
        media.try_reserve_exact(spans.len())?;
    }
    let mut key = origin;
    let mut from = 0;
    for span in spans {
        let start = span.start;
        let end = start
            .checked_add(span.tokens)
            .context("Inkling image span overflow")?;
        ensure!(
            from < start
                && start < end
                && end < ids.len()
                && ids[start - 1] == IMAGE
                && ids[start..end].iter().all(|&id| id == PATCH)
                && ids[end] == END,
            "unbound Inkling image span"
        );
        text(&ids[from..start - 1])?;
        key = ids[from..start].iter().copied().fold(key, extend);
        key = (0..span.tokens).fold(key, |key, row| extend_image(key, span.key(row)));
        if retain {
            media.push(Stamp {
                start,
                end,
                binding: span.binding(),
                after: key,
            });
        }
        from = end;
    }
    text(&ids[from..])?;
    Ok((ids[from..].iter().copied().fold(key, extend), media))
}

#[derive(Clone, Copy)]
pub(super) struct Prefix<'a> {
    pub(super) ids: &'a [u32],
    pub(super) media: &'a [Stamp],
}

impl<'a> Prefix<'a> {
    /// A file's proposed length cannot authorize a partial soft image.
    pub(super) fn through(self, position: usize) -> Option<Self> {
        let ids = self.ids.get(..position)?;
        let count = self.media.partition_point(|s| s.start < position);
        let media = &self.media[..count];
        if media.last().is_some_and(|s| s.end >= position) {
            return None;
        }
        Some(Self { ids, media })
    }

    pub(super) fn common(self, ids: &[u32], matches: impl Fn(usize, &Stamp) -> bool) -> usize {
        let common = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count();
        for (i, stamp) in self.media.iter().enumerate() {
            if stamp.start >= common {
                break;
            }
            if !matches(i, stamp) {
                return stamp.start;
            }
        }
        common
    }

    /// Every nonempty complete boundary ends in a text row, even when the
    /// last token is the image's END. The journal needs its predecessor too.
    pub(super) fn keys(self, origin: Hash) -> (Hash, Hash) {
        let (from, key) = self.media.last().map_or((0, origin), |s| (s.end, s.after));
        let last = self.ids.len() - 1;
        let before = self.ids[from..last].iter().copied().fold(key, extend);
        (before, extend(before, self.ids[last]))
    }

    pub(super) fn binding(self) -> Option<Hash> {
        if self.media.is_empty() {
            return None;
        }
        let mut hash = Sha256::new();
        for stamp in self.media {
            hash.update(stamp.binding);
        }
        Some(hash.finalize().into())
    }
}

impl Ledger {
    pub(super) fn input(&self) -> Prefix<'_> {
        Prefix {
            ids: &self.ids,
            media: &self.media,
        }
    }

    pub(super) fn current(&self, t: &Target<'_>) -> bool {
        Rc::ptr_eq(&self.lineage, &t.state.lineage)
            && self.ids.len() == t.cursor
            && self.live == t.prefix_key()
    }

    pub(super) fn parent(&self) -> usize {
        self.anchor.as_ref().map_or(0, Anchor::position)
    }
}

impl Recovery {
    pub(super) fn session_key(
        &self,
        t: &Target<'_>,
        session: Option<&str>,
        images: usize,
    ) -> Option<Namespace> {
        let free = self.payload_quota(t, images);
        let anchor = self.committed.as_ref().and_then(|l| l.anchor.as_ref());
        (free > 0 && free >= anchor.map_or(0, Anchor::bytes)).then(|| {
            session.map_or(Namespace::Anonymous, |name| {
                Namespace::Named(Sha256::digest(name.as_bytes()).into())
            })
        })
    }

    /// Ranking needs only the span bindings.
    pub(crate) fn rank_media(
        &self,
        t: &Target<'_>,
        session: Option<&str>,
        ids: &[u32],
        images: &[ImageSpan],
    ) -> (usize, bool) {
        let session = self.session_key(t, session, images.len());
        let (_, _, _, held) = self.lookup(t, session, ids, |i, stamp| {
            images.get(i).is_some_and(|span| stamp.matches(span))
        });
        // Another conversation gets the emptiest lane, and a copy.
        let own = self
            .shared(t, session, ids, |i, stamp| {
                images.get(i).is_some_and(|span| stamp.matches(span))
            })
            .is_none();
        (
            if own {
                held.min(ids.len().saturating_sub(1))
            } else {
                0
            },
            self.committed.as_ref().is_none_or(|ledger| {
                !ledger.current(t)
                    && (!Rc::ptr_eq(&ledger.lineage, &t.state.lineage) || ledger.anchor.is_none())
            }),
        )
    }

    /// The last kept position before the point where a prompt leaves the first
    /// prompt of this lane. It is then another conversation with the same
    /// beginning, such as the system prompt, and both may go on.
    pub(super) fn shared(
        &self,
        t: &Target<'_>,
        session: Option<Namespace>,
        ids: &[u32],
        matches: impl Fn(usize, &Stamp) -> bool + Copy,
    ) -> Option<&Anchor> {
        let (source, _, _, held) = self.lookup(t, session, ids, matches);
        let ledger = self.committed.as_ref()?;
        let kept = ledger.nearest(held)?;
        (source == Source::Ancestor
            && held == kept.position()
            && !kept.pre_marker
            && ledger.input().common(ids, matches) < ledger.opening)
            .then_some(kept)
    }

    pub(super) fn lookup(
        &self,
        t: &Target<'_>,
        session: Option<Namespace>,
        ids: &[u32],
        matches: impl Fn(usize, &Stamp) -> bool,
    ) -> (Source, usize, usize, usize) {
        let old = self
            .committed
            .as_ref()
            .filter(|l| Some(l.session) == session && Rc::ptr_eq(&l.lineage, &t.state.lineage));
        let common = old.map_or(0, |l| l.input().common(ids, matches));
        let mut parent = old.map_or(0, Ledger::parent);
        // A displaced IMAGE marker is a text row. Its journal can return
        // to the preceding text without importing any soft rows.
        if parent == common + 1 && common < ids.len() && old.is_some_and(|l| l.ids[common] == IMAGE)
        {
            parent = common;
        }
        // Positions inside the first read may come before the anchor.
        let marked = old.map_or(0, |l| l.reach(common));
        let reach = marked.max(if common >= parent { parent } else { 0 });
        // Every chat begins with the same few tokens. That alone does not make a
        // long one the conversation of this lane, or this lane's worth giving up.
        let longer = old.map_or(0, |l| l.ids.len()).max(ids.len());
        let related = reach >= STEP || longer < reach + STEP;
        let live = old.filter(|l| l.current(t));
        let lcp = live.map_or(0, |_| common);
        let source = if live.is_some() && lcp == t.position() {
            Source::Live
        } else if live.is_some()
            && lcp > 0
            && lcp + 1 == t.position()
            && lcp < ids.len()
            && t.state.previous.is_some()
        {
            Source::Predecessor
        } else if reach > 0
            && related
            && (reach != parent
                || ids.len() > parent
                || old
                    .and_then(|l| l.anchor.as_ref())
                    .is_some_and(|a| !a.pre_marker))
        {
            Source::Ancestor
        } else {
            Source::Cold
        };
        // What the lane itself can go on from: the furthest saved position
        // still inside this prompt, which is never before `parent`.
        let held = match source {
            Source::Live | Source::Predecessor => lcp,
            Source::Ancestor => reach,
            _ => 0,
        };
        (source, lcp, parent, held)
    }
}
