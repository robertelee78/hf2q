//! ADR-070 G3/V2: serial B2 control. A Turn exclusively owns both
//! the lane and publication rights. Dropping it abandons only its pending
//! capture; never advertise a speculative, cancelled or unconsumed tail.
use super::super::tile::Passing;
use super::{
    elements, extend, extend_image, install, MmapMut, Pool, Rc, Row, Target, VisitPlan, VOCAB,
};
use crate::serve::kv_persist::SaveWarning;
use crate::{
    arch::entries::inkling2_loop::{REPO, REVISION},
    core::{
        inkling_encoding::{asset_lock, IMAGE, PATCH},
        split_artifact::INKLING_PROFILE,
    },
};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::mem::size_of_val;

mod archive;
mod border;
mod cue;
mod image;
mod media;
mod trail;

pub use archive::Archive;
use archive::Snapshot;
pub(in super::super) use border::Border;
pub(super) use image::Spare;
use image::{Anchor, Journal, Layout};
use media::{Prefix, Stamp};
pub(super) use trail::TRAIL;

type Hash = [u8; 32];

/// A missing public session is a prefix-sharing namespace, not a name that
/// an explicit client can select. Named archive bytes remain unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Namespace {
    Anonymous,
    Named(Hash),
}

impl Namespace {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Anonymous => b"inkling2/anonymous/v1\0",
            Self::Named(hash) => hash,
        }
    }
}

/// The rows of one picture in the prompt; `start` is the first PATCH. The
/// digest covers its pixels as the model sees them, the grid, the projector's
/// weights and the tower's arithmetic. Rows with equal keys are equal, so a
/// picture inside a reused prefix need not be computed.
#[derive(Clone, Copy)]
pub(crate) struct ImageSpan {
    pub start: usize,
    pub tokens: usize,
    pub digest: Hash,
}

impl ImageSpan {
    /// Of one row, counted from the start of the picture.
    pub(crate) fn key(&self, row: usize) -> Hash {
        Sha256::new()
            .chain_update(b"inkling2_loop/picture-row/v1\0")
            .chain_update(self.digest)
            .chain_update((row as u64).to_le_bytes())
            .finalize()
            .into()
    }
}

fn text(ids: &[u32]) -> Result<()> {
    ensure!(
        ids.iter()
            .all(|&id| (id as usize) < VOCAB && !matches!(id, IMAGE | PATCH)),
        "Inkling text recovery cannot consume image controls or padding"
    );
    Ok(())
}

// A closed producer profile, not request-supplied assertions of compatibility.
// The canonical bytes (including every disabled site) must agree exactly.
fn identity(t: &Target<'_>) -> Result<Vec<u8>> {
    let glp = t.bank.glp.as_ref().map(|p| &p.envelope);
    let visits = VisitPlan::reference()
        .0
        .map(|v| [v.physical, v.pass, v.cache_slot, u32::from(v.global)]);
    if let Some(tokenizer) = &t.bank.tokenizer_identity {
        return Ok(serde_json::to_vec(&serde_json::json!({
            "schema":"hf2q.inkling2_loop.recovery.v1", "model":t.identity(),
            "arithmetic":"inkling2-public-gguf-v1", "origin":hex::encode(t.state.origin),
            "tokenizer":tokenizer, "renderer":"inkling2-native-s1-v1",
            "visits":visits.as_slice(),
            "kv":"bf16-le/physical/8x128/global-full/local-1024",
            "conv":"bf16-le/4-raw-rings/4x[1024,1024,2304,2304]",
            "head":"stored-ggml/f32-softcap30/200058",
            "decoder":"serial-target", "draft":null,
            "glp_bytes":glp.map(|g| hex::encode(g.cache_identity())),
            "glp_sites":glp.map(|g| g.vector().hook_point.as_str()),
            "glp_dose":glp.map(|g| g.alpha()),
        }))?);
    }
    Ok(serde_json::to_vec(&serde_json::json!({
        "schema":"hf2q.inkling2_loop.recovery.v1", "model":t.identity(),
        "source":REPO, "revision":REVISION, "value_mode":INKLING_PROFILE,
        "arithmetic":Target::ARITHMETIC, "origin":hex::encode(t.state.origin),
        "tokenizer":[asset_lock("tokenizer.json")["sha256"],
            asset_lock("tokenizer_config.json")["sha256"], asset_lock("tiktoken/tokenizer.model")["sha256"]],
        "renderer":"inkling2-native-s1-v1", "template":asset_lock("chat_template.jinja")["sha256"],
        "visits":visits.as_slice(),
        "kv":"bf16-le/physical/8x128/global-full/local-1024",
        "conv":"bf16-le/4-raw-rings/4x[1024,1024,2304,2304]",
        "head":"T-eager-bf16-projection/f32-softcap30/200058",
        "decoder":"serial-target", "draft":null, "draft_state":null, "capture_state":null,
        "projector":null, "image_digest":null, "image_positions":null,
        "glp_bytes":glp.map(|g| hex::encode(g.cache_identity())),
        "glp_sites":glp.map(|g| g.vector().hook_point.as_str()), "glp_dose":glp.map(|g| g.alpha()),
        "graft_digest":null, "graft_sites":null, "graft_positions":null,
    }))?)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Cold,
    Live,
    Predecessor,
    Ancestor,
    Disk,
    /// From another lane, which keeps its conversation.
    Copy,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Receipt {
    pub source: Source,
    pub cached: usize,
    pub prompt: usize,
    pub live_lcp: usize,
    pub parent: usize,
    pub preserved: bool,
    pub spilled: bool,
    pub decoder: &'static str,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Commit {
    pub cursor: usize,
    pub anchor: usize,
    pub retained_bytes: usize,
    pub persisted: bool,
}

struct Ledger {
    session: Namespace,
    lineage: Rc<()>,
    ids: Vec<u32>,
    media: Vec<Stamp>,
    live: Hash,
    publication: Option<(usize, archive::Publication)>,
    anchor_publication: Option<archive::Publication>,
    anchor: Option<Anchor>,
    /// The length of the prompt that `anchor` was kept in.
    opening: usize,
    trail: Vec<Anchor>,
    prompt_undo: Option<Journal>,
    canonical_cue: bool,
}

// The single committed parent and its live ledger share an ID allocation.
// Pending and retained cue journals, the anchor and its trail share one lane grant.
// The lower of the caller's limit and G2's lane grant is binding throughout.
pub struct Recovery {
    origin: Hash,
    identity: Vec<u8>,
    quota: usize,
    committed: Option<Ledger>,
    archive: Option<Archive>,
    deferred: bool,
}

/// Memory for the next positions. From `trail::RINGS` on all take the same.
fn prepare(t: &Target<'_>) -> Result<()> {
    let bytes = Anchor::extent(t, t.capacity)?;
    t.state.pool.prepare(bytes);
    Ok(())
}

impl Recovery {
    pub fn new(t: &Target<'_>) -> Result<Self> {
        let plan = &t
            .admission()
            .context("Inkling recovery requires a G2 reservation")?
            .plan;
        ensure!(
            t.valid == VOCAB && cfg!(target_endian = "little"),
            "only the G2 serial target can resume"
        );
        Ok(Self {
            origin: t.state.origin,
            identity: identity(t)?,
            quota: usize::try_from(plan.checkpoint_bytes())?,
            committed: None,
            archive: None,
            deferred: false,
        })
    }

    pub fn with_quota(t: &Target<'_>, max_bytes: usize) -> Result<Self> {
        let mut recovery = Self::new(t)?;
        recovery.quota = recovery.quota.min(max_bytes);
        Ok(recovery)
    }

    pub fn attach(&mut self, archive: Archive) {
        if let Some(ledger) = &mut self.committed {
            ledger.publication = None;
            ledger.anchor_publication = None;
        }
        self.archive = Some(archive);
    }

    /// Native scheduling publishes only when the worker is idle or a
    /// conversation leaves its lane. Direct Recovery users remain immediate.
    pub(crate) fn defer_persistence(&mut self) {
        self.deferred = true;
    }

    fn payload_quota(&self, t: &Target<'_>, pending: usize) -> usize {
        // Live and pending exact IDs and media stamps may coexist. The
        // rows of a picture belong to the job that reads it.
        let retained = self.committed.as_ref();
        self.quota
            .saturating_sub(2 * t.capacity * size_of::<u32>())
            .saturating_sub(
                (retained.map_or(0, |l| l.media.capacity()) + pending) * size_of::<Stamp>(),
            )
            .saturating_sub(
                retained
                    .and_then(|l| l.prompt_undo.as_ref())
                    .map_or(0, |undo| undo.charge),
            )
    }

    /// What an image from the disk may take beside the saved positions.
    fn staging_quota(&self, t: &Target<'_>, pending: usize) -> usize {
        let retained = self.committed.as_ref().map_or(0, |l| {
            l.anchor.as_ref().map_or(0, Anchor::bytes) + l.trail_bytes()
        });
        self.payload_quota(t, pending).saturating_sub(retained)
    }

    /// Before moving this session off its slot, callers can also persist the
    /// live (post-decode) boundary. Never spill a cancelled request's writes.
    pub fn spill(&self, t: &Target<'_>) -> Result<bool> {
        t.state.check(&t.slots, t.cursor)?;
        let Some(l) = self.committed.as_ref().filter(|l| l.current(t)) else {
            return Ok(false);
        };
        if let (Some(archive), Some((position, saved))) = (&self.archive, &l.publication) {
            if *position == t.cursor && archive.current(saved) {
                return Ok(true);
            }
        }
        Ok(self
            .save(t, l.session, l.input(), Snapshot::Live)?
            .is_some())
    }

    /// Stream only successful resident state, retaining publication receipts
    /// so repeated idle/shutdown visits never rewrite an unchanged image.
    pub(crate) fn flush(&mut self, t: &Target<'_>) -> Result<bool> {
        self.flush_while(t, || true)
    }

    /// Recheck readiness between individual images, not just between lanes.
    /// Once an image starts, its bounded atomic publication may finish.
    pub(crate) fn flush_while(
        &mut self,
        t: &Target<'_>,
        mut ready: impl FnMut() -> bool,
    ) -> Result<bool> {
        let Some(mut ledger) = self.committed.take() else {
            return Ok(false);
        };
        let result = self.flush_ledger(t, &mut ledger, &mut ready);
        self.committed = Some(ledger);
        result
    }

    fn flush_ledger(
        &self,
        t: &Target<'_>,
        ledger: &mut Ledger,
        ready: &mut dyn FnMut() -> bool,
    ) -> Result<bool> {
        if !Rc::ptr_eq(&ledger.lineage, &t.state.lineage) {
            return Ok(false);
        }
        t.state.check(&t.slots, t.cursor)?;
        let Some(archive) = &self.archive else {
            return Ok(false);
        };
        let live = ledger.current(t);
        let prompt = ledger.ids.len() - usize::from(ledger.canonical_cue);
        let prompt_anchor = ledger.anchor.as_ref().filter(|anchor| {
            ledger.canonical_cue && !anchor.pre_marker && anchor.position() == prompt
        });
        let position = if ledger.prompt_undo.is_some() || prompt_anchor.is_some() {
            prompt
        } else {
            ledger.ids.len()
        };
        let current = |saved: &Option<archive::Publication>| {
            saved.as_ref().is_some_and(|saved| archive.current(saved))
        };
        if let Some(anchor) = ledger
            .anchor
            .as_ref()
            .filter(|anchor| !anchor.pre_marker && (!live || anchor.position() != position))
        {
            if !current(&ledger.anchor_publication)
                && !ledger
                    .publication
                    .as_ref()
                    .is_some_and(|(position, saved)| {
                        *position == anchor.position() && archive.current(saved)
                    })
            {
                if !ready() {
                    return Ok(false);
                }
                let input = ledger
                    .input()
                    .through(anchor.position())
                    .context("partial Inkling archive ancestor")?;
                ledger.anchor_publication =
                    self.save(t, ledger.session, input, Snapshot::Anchor(anchor))?;
            }
        }
        // The lane of a cancelled or cut turn holds rows that nobody kept. The
        // append-only global prefix of a saved position is still resident, so
        // publish the newest of those, never an image of the lane itself.
        let new = ledger.parent() + 1..=t.cursor;
        let mark = ledger.trail.last().filter(|m| new.contains(&m.position()));
        if !live && mark.is_none() {
            return Ok(false);
        }
        if ledger
            .publication
            .as_ref()
            .is_some_and(|(_, saved)| archive.current(saved))
        {
            return Ok(live);
        }
        if !ready() {
            return Ok(false);
        }
        let (position, snapshot) = if let Some(mark) = mark.filter(|_| !live) {
            (mark.position(), Snapshot::Anchor(mark))
        } else if let Some(undo) = &ledger.prompt_undo {
            let undo = bytemuck::cast_slice(&undo.data[..]);
            (position, Snapshot::BeforeCue(undo))
        } else if let Some(anchor) = prompt_anchor {
            (position, Snapshot::Anchor(anchor))
        } else {
            (position, Snapshot::Live)
        };
        let input = ledger
            .input()
            .through(position)
            .context("partial Inkling archive prompt")?;
        ledger.publication = self
            .save(t, ledger.session, input, snapshot)?
            .map(|saved| (position, saved));
        Ok(live && ledger.publication.is_some())
    }

    fn save(
        &self,
        t: &Target<'_>,
        session: Namespace,
        input: Prefix<'_>,
        snapshot: Snapshot<'_>,
    ) -> Result<Option<archive::Publication>> {
        let Some(archive) = &self.archive else {
            return Ok(None);
        };
        static WARNING: SaveWarning = SaveWarning::new();
        match archive.save(t, &self.identity, session, input, snapshot) {
            Ok(saved) => {
                if saved.is_some() {
                    WARNING.saved();
                }
                Ok(saved)
            }
            Err(err) => {
                WARNING.failed(&format_args!("{err:#}"));
                Ok(None)
            }
        }
    }

    fn disk(
        &self,
        t: &mut Target<'_>,
        session: Namespace,
        input: Prefix<'_>,
        minimum: usize,
    ) -> Result<bool> {
        let Some(archive) = &self.archive else {
            return Ok(false);
        };
        let quota = self.staging_quota(t, input.media.len());
        let found = match archive.find(t, &self.identity, session, input, quota, minimum) {
            Ok(found) => found,
            Err(err) => {
                tracing::warn!(%err, "Inkling archive miss");
                return Ok(false);
            }
        };
        let Some((layout, image)) = found else {
            return Ok(false);
        };
        let prefix = input
            .through(layout.position)
            .context("partial Inkling restore")?;
        layout.apply(t, &image, prefix)?;
        Ok(true)
    }

    pub fn resume<'a, 'd>(
        &'a mut self,
        t: &'a mut Target<'d>,
        session: Option<&str>,
        ids: &[u32],
    ) -> Result<Turn<'a, 'd>> {
        self.resume_media(t, session, ids, &[], &[])
    }

    pub(crate) fn resume_media<'a, 'd>(
        &'a mut self,
        t: &'a mut Target<'d>,
        session: Option<&str>,
        ids: &[u32],
        images: &[ImageSpan],
        others: &[(&Target<'d>, &Recovery)],
    ) -> Result<Turn<'a, 'd>> {
        t.state.check(&t.slots, t.cursor)?;
        ensure!(
            self.origin == t.state.origin && t.admission().is_some(),
            "wrong Inkling recovery owner"
        );
        ensure!(
            !ids.is_empty() && ids.len() <= t.capacity,
            "invalid Inkling prompt length"
        );
        ensure!(
            session.is_none_or(|s| !s.is_empty()),
            "empty Inkling session"
        );
        let name = session;
        let session = self.session_key(t, name, images.len());
        let (expected, media) = media::prepare(self.origin, ids, images, session.is_some())?;
        let input = Prefix { ids, media: &media };
        let (mut source, lcp, parent, held) =
            self.lookup(t, session, ids, |i, stamp| media.get(i) == Some(stamp));
        // No lane was free for another conversation, so it takes this one.
        let displaces = self
            .shared(t, session, ids, |i, stamp| media.get(i) == Some(stamp))
            .is_some();
        if displaces && self.deferred {
            self.flush(t)?;
        }
        // Direct Recovery retains its immediate divergent-branch policy.
        // The native worker only writes here on actual slot displacement,
        // never ahead of a same-conversation append or ancestor rewind.
        let spilled = if self.deferred {
            source == Source::Cold && self.flush(t)?
        } else {
            source != Source::Live && self.spill(t)?
        };
        // The disk may hold more of this very prompt than the lane does: a
        // branch it left, or the turns before a cancelled one.
        let ahead = match (&self.archive, session) {
            (Some(archive), Some(session)) if self.deferred && source != Source::Cold => {
                archive.holds_more(t, &self.identity, session, input, held)
            }
            _ => None,
        };
        match source {
            Source::Live => (),
            Source::Predecessor => t.trim(lcp)?,
            Source::Ancestor => {
                let ledger = self
                    .committed
                    .as_ref()
                    .context("missing Inkling ancestor")?;
                let anchor = ledger.nearest(held).context("missing Inkling anchor")?;
                let prefix = ledger
                    .input()
                    .through(anchor.position())
                    .context("partial Inkling anchor")?;
                anchor.rewind(t, prefix)?;
                if t.cursor > held {
                    t.trim(held)?;
                }
            }
            Source::Cold => {
                // Neither the old global history nor its rings are reusable.
                // Release that grant *before* attempting a disk allocation.
                self.committed = None;
                let shared = others.iter().filter_map(|(lane, recovery)| {
                    let same = |i, stamp: &Stamp| media.get(i) == Some(stamp);
                    let session = recovery.session_key(lane, name, images.len());
                    Some((lane, recovery.shared(lane, session, ids, same)?))
                });
                let mut held = 0;
                if let Some((lane, anchor)) = shared.max_by_key(|(_, a)| a.position()) {
                    held = anchor.position();
                    let prefix = input.through(held).context("partial Inkling copy")?;
                    let start = std::time::Instant::now();
                    anchor.copy(lane, t, prefix)?;
                    tracing::debug!(held, elapsed = ?start.elapsed(), "Inkling lane copy");
                    source = Source::Copy;
                }
                if let Some(session) = session.filter(|_| self.archive.is_some()) {
                    if self.disk(t, session, input, held)? {
                        source = Source::Disk;
                    }
                }
                if source == Source::Cold {
                    t.reset()?;
                }
            }
            Source::Disk | Source::Copy => unreachable!(),
        }
        // Keep the validated position *installed* as the fallback. Its ledger
        // stays too, unless the candidate only fits in the room it takes.
        if ahead.is_some() || (spilled && source == Source::Ancestor) {
            let bytes = image::charge(t, ahead.unwrap_or(0))?;
            let fits = bytes <= self.payload_quota(t, media.len());
            if spilled || (fits && bytes > self.staging_quota(t, media.len())) {
                self.committed = None;
            }
            let conversation = session.context("missing Inkling fork session")?;
            let reached = t.cursor;
            if self.disk(t, conversation, input, reached)? {
                source = Source::Disk;
            }
        }
        // A head is not a cached token. On equality replay exactly one row;
        // both compact and portable images carry its destructive undo cells.
        if t.cursor == ids.len() {
            t.trim(t.cursor - 1)?;
        }
        // Until a row runs, the lane still ends where its last turn did, and
        // a cancelled request must leave that turn's prompt journal alone.
        if let Some(ledger) = self.committed.as_mut().filter(|l| !l.current(t)) {
            ledger.prompt_undo = None;
        }
        let resident = !spilled
            && matches!(
                source,
                Source::Live | Source::Ancestor | Source::Predecessor
            );
        let preserved = parent > 0 && self.committed.is_some() && t.cursor >= parent && resident;
        // Positions after it borrow global rows this lane is about to replace.
        if let Some(ledger) = &mut self.committed {
            ledger.trail.retain(|a| a.position() <= t.cursor);
        }
        let mut points = Vec::new();
        if preserved {
            let l = self.committed.as_mut().context("missing Inkling parent")?;
            if parent < l.parent() {
                l.anchor
                    .as_mut()
                    .context("missing Inkling marker")?
                    .keep_before_marker(t)?;
            }
            l.lineage = Rc::clone(&t.state.lineage);
        } else if let Some(ledger) = self.committed.take().filter(|_| resident) {
            points = ledger.trail;
        }
        let receipt = Receipt {
            source,
            cached: t.cursor,
            prompt: ids.len(),
            live_lcp: lcp,
            parent,
            preserved,
            spilled,
            decoder: "serial-target",
        };
        t.borders.clear();
        t.passed.clear();
        t.finish = None;
        t.enable_drafts()?;
        let mut turn = Turn {
            owner: self,
            target: t,
            receipt,
            session,
            expected,
            controls: Sha256::digest(bytemuck::cast_slice(ids)).into(),
            media,
            anchor: None,
            points,
            finish: None,
            displaces,
            last_message: crate::core::inkling_encoding::last_message(ids),
            pending: None,
        };
        if preserved {
            let mark = turn.mark(trail::STEP)?;
            if let Some(ledger) = &mut turn.owner.committed {
                ledger.trail.extend(mark);
            }
        }
        Ok(turn)
    }
}

struct Pending {
    ids: Vec<u32>,
    cue: Option<cue::Cue>,
    prompt_undo: Option<Journal>,
    // The end of this prompt. A failed turn must not leave it with older IDs.
    mark: Option<Anchor>,
}

#[must_use = "dropping the turn cancels its capture"]
pub struct Turn<'a, 'd> {
    owner: &'a mut Recovery,
    target: &'a mut Target<'d>,
    receipt: Receipt,
    session: Option<Namespace>,
    expected: Hash,
    controls: Hash,
    media: Vec<Stamp>,
    anchor: Option<Anchor>,
    /// Positions inside this prompt. A failed or cancelled read drops them.
    points: Vec<Anchor>,
    /// The end of the prompt, kept by the tile that read it.
    finish: Option<Border>,
    /// Another conversation, which had this lane, ends with this turn.
    displaces: bool,
    last_message: Option<usize>,
    pending: Option<Pending>,
}

impl<'a, 'd> Turn<'a, 'd> {
    pub(crate) fn target(&mut self) -> &mut Target<'d> {
        self.target
    }

    /// Return both exclusive borrows to the idle slot. Cancellation
    /// discards the pending capture without publishing it.
    pub(crate) fn settle(
        mut self,
        generated: Option<&[u32]>,
    ) -> Result<(&'a mut Target<'d>, &'a mut Recovery)> {
        self.target.give_space();
        self.target.passed.clear();
        if let Some(ids) = generated {
            self.publish(ids)?;
        }
        Ok((self.target, self.owner))
    }

    pub fn receipt(&self) -> Receipt {
        self.receipt
    }

    pub fn cached(&self) -> usize {
        self.receipt.cached
    }

    pub fn prefill(&mut self, chunk: &[u32]) -> Result<Row> {
        ensure!(
            self.pending.is_none() && chunk.len() <= self.receipt.prompt - self.target.position(),
            "Inkling prefill outside pending prompt"
        );
        text(chunk)?;
        self.target.prefill(chunk)
    }

    /// Capture the first available text boundary, including the IMAGE marker
    /// but no patch. Keep this private until the entire turn commits.
    pub(crate) fn before_image(&mut self) -> Result<()> {
        ensure!(
            self.media.iter().any(|s| s.start == self.target.cursor),
            "wrong Inkling image boundary"
        );
        self.collect();
        self.keep(1)
    }

    /// Keep the last window border before the last message of a new prompt, so
    /// that this message can be changed. The end of the prompt and its journals
    /// must still fit beside it. An earlier turn has left such a position
    /// already, unless much of the conversation is read new. A long read keeps
    /// more borders on its way. `alone`: nobody writes and no shorter
    /// prompt may go first, so the next tile may be a wide one. `rows` of text follow from here.
    pub(crate) fn before_text(&mut self, alone: bool, rows: usize) -> Result<()> {
        let at = self.target.cursor;
        self.collect();
        self.target.borders.clear();
        self.target.finish = None;
        // The place before the last message is kept only once.
        let last = self.last_message;
        let last = last.filter(|_| !self.receipt.preserved && self.anchor.is_none());
        let run = self.target.run(rows, |after| {
            let near = self.near(at + after, rows - after);
            if self.session.is_none() {
                Passing::Free
            } else if last.is_some_and(|start| near.contains(&start)) {
                Passing::Stop
            } else if self.wanted_inside(near) {
                Passing::Keep
            } else {
                Passing::Free
            }
        });
        let (joined, inside) = run.filter(|_| alone).unzip();
        self.target.joined = joined;
        if !self.media.iter().any(|image| image.cuts(at)) {
            let near = self.near(at, rows);
            if at >= self.receipt.cached + trail::STEP
                && self.last_message.is_some_and(|start| near.contains(&start))
            {
                self.keep(3)?;
            }
            self.mark_inside(rows)?;
        }
        for after in inside.unwrap_or_default() {
            self.keep_inside(after)?;
        }
        self.keep_finish(rows)?;
        // While the GPU reads: what the next tile or prompt will want.
        if self.session.is_some() {
            prepare(self.target)?;
        }
        Ok(())
    }

    /// The positions for which the border at `at` is the last one before them,
    /// with `rows` of text from there. No position is kept right after a
    /// picture, so the next border may lie in the text that follows it.
    pub(super) fn near(&self, at: usize, rows: usize) -> std::ops::Range<usize> {
        let mut next = at + self.target.cut(at, rows);
        while let Some(image) = self.media.iter().find(|image| image.start == next) {
            let starts = self.media.iter().map(|image| image.start);
            let text = starts.filter(|&start| start > next).min();
            let text = text
                .unwrap_or(self.receipt.prompt)
                .saturating_sub(image.end);
            next = image.end + self.target.cut(image.end, text);
        }
        at..next
    }

    /// Capture the settled position of a new prompt, if it is the first.
    fn keep(&mut self, share: usize) -> Result<()> {
        if self.session.is_none() || self.receipt.preserved || self.anchor.is_some() {
            return Ok(());
        }
        let t = &*self.target;
        t.state.check(&t.slots, t.cursor)?;
        ensure!(self.pending.is_none(), "Inkling position after the prompt");
        let quota = self.owner.payload_quota(t, self.media.capacity());
        self.anchor = Anchor::capture(t, quota / share)?;
        Ok(())
    }

    /// Transition from settled prefill to decode. No checkpoint is published
    /// on this path, including when the client stalls immediately afterward.
    pub fn retain(&mut self, prompt: &[u32]) -> Result<()> {
        let t = &*self.target;
        t.state.check(&t.slots, t.cursor)?;
        ensure!(
            self.pending.is_none()
                && t.cursor == self.receipt.prompt
                && prompt.len() == t.cursor
                && t.prefix_key() == self.expected
                && Hash::from(Sha256::digest(bytemuck::cast_slice(prompt))) == self.controls,
            "Inkling prefill does not match the requested prompt"
        );
        self.collect();
        let t = &*self.target;
        // The lane moved on. Release the older journal before any capture.
        if let Some(ledger) = &mut self.owner.committed {
            ledger.prompt_undo = None;
        }
        let mut ids = Vec::new();
        let mut mark = None;
        if self.session.is_some() {
            ids.try_reserve_exact(t.capacity)?;
            ids.extend_from_slice(prompt);
            if self.receipt.preserved {
                mark = self.mark(trail::STEP)?;
            } else if self.anchor.is_some() {
                mark = self.mark(0)?;
            } else {
                let quota = self.owner.payload_quota(t, self.media.capacity());
                self.anchor = self.settled(quota)?;
            }
        }
        self.finish = None;
        self.pending = Some(Pending {
            ids,
            cue: None,
            prompt_undo: None,
            mark,
        });
        Ok(())
    }

    pub fn token(&mut self, token: u32) -> Result<Row> {
        ensure!(
            self.pending.is_some(),
            "Inkling decode before prompt completion"
        );
        text(&[token])?;
        self.target.token(token)
    }

    /// Call only after the successful terminal send. The sampler may include
    /// one newly selected but not yet consumed token; it has no KV/conv rows.
    pub fn finish(mut self, generated: &[u32]) -> Result<Commit> {
        self.publish(generated)
    }

    fn publish(&mut self, generated: &[u32]) -> Result<Commit> {
        let t = &mut *self.target;
        t.state.check(&t.slots, t.cursor)?;
        let mut pending = self
            .pending
            .take()
            .context("missing Inkling turn capture")?;
        let fed = t
            .cursor
            .checked_sub(self.receipt.prompt)
            .context("invalid Inkling cursor")?;
        text(generated)?;
        ensure!(
            (fed..=fed + 1).contains(&generated.len())
                && generated[..fed].iter().copied().fold(self.expected, extend) == t.prefix_key(),
            "Inkling continuation differs from executed tokens"
        );
        // Validate the entire executed tail before discarding any of it.
        let restored_cue = pending.cue.is_some();
        if let Some(cue) = pending.cue.take() {
            cue.restore(t, self.expected, generated)?;
        } else {
            pending.prompt_undo = None;
        }
        let mut commit = Commit {
            cursor: t.cursor,
            anchor: 0,
            retained_bytes: 0,
            persisted: false,
        };
        if let Some(session) = self.session {
            let mut publication = None;
            let mut anchor_publication = None;
            if let Some(anchor) = self.anchor.as_ref().filter(|_| !self.owner.deferred) {
                let prefix = Prefix {
                    ids: &pending.ids,
                    media: &self.media,
                }
                .through(anchor.layout.position)
                .context("partial Inkling anchor")?;
                let saved = self
                    .owner
                    .save(t, session, prefix, Snapshot::Anchor(anchor))?;
                commit.persisted = saved.is_some();
                if anchor.layout.position == t.cursor {
                    publication = saved.map(|saved| (t.cursor, saved));
                } else {
                    anchor_publication = saved;
                }
            }
            pending
                .ids
                .extend_from_slice(&generated[..t.cursor - self.receipt.prompt]);
            // An empty thought leaves the live cursor one ASSISTANT beyond
            // the request. Persist the replayable prompt, not that longer
            // prefix. Only an exact live publication may suppress a later spill.
            if !self.owner.deferred
                && self
                    .anchor
                    .as_ref()
                    .is_none_or(|a| a.layout.position != t.cursor)
            {
                let live = Prefix {
                    ids: &pending.ids,
                    media: &self.media,
                };
                if let Some(undo) = pending.prompt_undo.take() {
                    let prompt = Prefix {
                        ids: &pending.ids[..self.receipt.prompt],
                        ..live
                    };
                    publication = self
                        .owner
                        .save(
                            t,
                            session,
                            prompt,
                            Snapshot::BeforeCue(bytemuck::cast_slice(&undo.data[..])),
                        )?
                        .map(|saved| (self.receipt.prompt, saved));
                    commit.persisted |= publication.is_some();
                } else if !restored_cue {
                    publication = self
                        .owner
                        .save(t, session, live, Snapshot::Live)?
                        .map(|saved| (t.cursor, saved));
                    commit.persisted |= publication.is_some();
                }
            }
            let mut trail = Vec::new();
            let mut opening = self.receipt.prompt;
            if self.receipt.preserved {
                if let Some(old) = self.owner.committed.take() {
                    let parent = old.parent();
                    let saved_parent = old
                        .publication
                        .filter(|(position, _)| *position == parent)
                        .map(|(_, saved)| saved);
                    anchor_publication = old.anchor_publication.or(saved_parent);
                    self.anchor = old.anchor;
                    if !self.displaces {
                        opening = old.opening;
                    }
                    trail = old.trail;
                }
            }
            trail.append(&mut self.points);
            trail.extend(pending.mark.take());
            let prompt_undo = pending.prompt_undo;
            let ledger = Ledger {
                session,
                ids: pending.ids,
                media: std::mem::take(&mut self.media),
                anchor: self.anchor.take(),
                opening,
                trail,
                lineage: Rc::clone(&t.state.lineage),
                live: t.prefix_key(),
                publication,
                anchor_publication,
                prompt_undo,
                canonical_cue: restored_cue,
            };
            commit.anchor = ledger.parent();
            commit.retained_bytes = ledger.ids.capacity() * size_of::<u32>()
                + ledger.media.capacity() * size_of::<Stamp>()
                + ledger.anchor.as_ref().map_or(0, Anchor::bytes)
                + ledger.trail_bytes()
                + ledger.prompt_undo.as_ref().map_or(0, |undo| undo.charge);
            self.owner.committed = Some(ledger);
        }
        Ok(commit)
    }
}
