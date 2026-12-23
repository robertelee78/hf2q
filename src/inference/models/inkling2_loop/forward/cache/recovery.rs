//! ADR-070 G3/V2: serial B2 control. A Turn exclusively owns both
//! the lane and publication rights. Dropping it abandons only its pending
//! capture; never advertise a speculative, cancelled or unconsumed tail.
use super::{
    elements, extend, extend_image, install, MmapMut, Pool, Rc, Row, Target, VisitPlan, VOCAB,
    WIDTH,
};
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
use std::{mem::size_of_val, sync::Arc};

mod archive;
mod cue;
mod image;
mod media;
#[cfg(test)]
mod proof;

pub use archive::Archive;
use archive::Snapshot;
use image::{Anchor, Layout};
use media::{Prefix, Stamp};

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

/// `start` is the first PATCH. The media owner binds the original bytes,
/// geometry and preprocessing policy; the target verifies the projector set.
#[derive(Clone)]
pub(crate) struct ProjectedSpan {
    pub start: usize,
    pub rows: Arc<[f32]>,
    pub digest: [u8; 32],
    pub identity: String,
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
            "capacity":t.capacity, "visits":visits.as_slice(),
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
        "capacity":t.capacity, "visits":visits.as_slice(),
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
    publication: Option<archive::Publication>,
    anchor: Option<Anchor>,
}

// The single committed parent and its live ledger share an ID allocation.
// A pending cue undo and the sole anchor share one lane grant.
// The lower of the caller's limit and G2's lane grant is binding throughout.
pub struct Recovery {
    origin: Hash,
    identity: Vec<u8>,
    quota: usize,
    committed: Option<Ledger>,
    archive: Option<Archive>,
}

impl Recovery {
    pub fn new(t: &Target<'_>) -> Result<Self> {
        let plan = &t
            .admission()
            .context("Inkling recovery requires a G2 reservation")?
            .plan;
        ensure!(
            !plan.bundled && t.valid == VOCAB && cfg!(target_endian = "little"),
            "only the G2 serial target can resume"
        );
        Ok(Self {
            origin: t.state.origin,
            identity: identity(t)?,
            quota: usize::try_from(plan.checkpoint_bytes())?,
            committed: None,
            archive: None,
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
        }
        self.archive = Some(archive);
    }

    pub(crate) fn retained_cursor(&self, t: &Target<'_>) -> Option<usize> {
        self.committed
            .as_ref()
            .filter(|ledger| ledger.current(t))
            .map(|ledger| ledger.ids.len())
    }

    fn payload_quota(&self, t: &Target<'_>, pending: usize) -> usize {
        // Live and pending exact IDs and media stamps may coexist. The
        // projected buffers themselves belong to the admitted media job.
        let retained = self.committed.as_ref().map_or(0, |l| l.media.capacity());
        self.quota
            .saturating_sub(2 * t.capacity * size_of::<u32>())
            .saturating_sub((retained + pending) * size_of::<Stamp>())
    }

    /// Before moving this session off its slot, callers can also persist the
    /// live (post-decode) boundary. Never spill a cancelled request's writes.
    pub fn spill(&self, t: &Target<'_>) -> Result<bool> {
        t.state.check(&t.slots, t.cursor)?;
        let Some(l) = self.committed.as_ref().filter(|l| l.current(t)) else {
            return Ok(false);
        };
        if let (Some(archive), Some(saved)) = (&self.archive, &l.publication) {
            if archive.current(saved) {
                return Ok(true);
            }
        }
        Ok(self
            .save(t, l.session, l.input(), Snapshot::Live)?
            .is_some())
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
        match archive.save(t, &self.identity, session, input, snapshot) {
            Err(err) if err.is::<std::io::Error>() || err.is::<rustix::io::Errno>() => {
                tracing::warn!(%err, "Inkling archive unavailable; retaining in memory only");
                Ok(None)
            }
            result => result,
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
        let quota = self.payload_quota(t, input.media.len());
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
        self.resume_media(t, session, ids, &[])
    }

    pub(crate) fn resume_media<'a, 'd>(
        &'a mut self,
        t: &'a mut Target<'d>,
        session: Option<&str>,
        ids: &[u32],
        images: &[ProjectedSpan],
    ) -> Result<Turn<'a, 'd>> {
        t.state.check(&t.slots, t.cursor)?;
        ensure!(
            self.origin == t.state.origin && t.admission().is_some_and(|a| !a.plan.bundled),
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
        let session = self.session_key(t, session, images.len());
        let (expected, media) =
            media::prepare(self.origin, t.identity(), ids, images, session.is_some())?;
        let input = Prefix { ids, media: &media };
        let (mut source, lcp, parent) =
            self.lookup(t, session, ids, |i, stamp| media.get(i) == Some(stamp));
        // ADR-068 D/H: full-live appends never replace a usable common
        // parent. For a divergent rewind spill *before* the first write, or
        // preserve that parent even on successful seed-only completion.
        let spilled = source != Source::Live && self.spill(t)?;
        match source {
            Source::Live => (),
            Source::Predecessor => t.trim(lcp)?,
            Source::Ancestor => {
                let ledger = self
                    .committed
                    .as_ref()
                    .context("missing Inkling ancestor")?;
                let anchor = ledger.anchor.as_ref().context("missing Inkling anchor")?;
                let prefix = ledger
                    .input()
                    .through(ledger.parent())
                    .context("partial Inkling anchor")?;
                anchor.rewind(t, prefix)?;
                if t.cursor > parent {
                    t.trim(parent)?;
                }
                // A previously displaced branch may match more than this
                // ancestor. Keep the validated ancestor *installed* as the
                // fallback, freeing its host grant before staging a candidate.
                if spilled {
                    self.committed = None;
                    let conversation = session.context("missing Inkling fork session")?;
                    if self.disk(t, conversation, input, parent)? {
                        source = Source::Disk;
                    }
                }
            }
            Source::Cold => {
                // Neither the old global history nor its rings are reusable.
                // Release that grant *before* attempting a disk allocation.
                self.committed = None;
                if let Some(session) = session.filter(|_| self.archive.is_some()) {
                    if self.disk(t, session, input, 0)? {
                        source = Source::Disk;
                    }
                }
                if source == Source::Cold {
                    t.reset()?;
                }
            }
            Source::Disk => unreachable!(),
        }
        // A head is not a cached token. On equality replay exactly one row;
        // both compact and portable images carry its destructive undo cells.
        if t.cursor == ids.len() {
            t.trim(t.cursor - 1)?;
        }
        let preserved = parent > 0
            && t.cursor >= parent
            && !spilled
            && matches!(
                source,
                Source::Live | Source::Ancestor | Source::Predecessor
            );
        if preserved {
            let l = self.committed.as_mut().context("missing Inkling parent")?;
            if parent < l.parent() {
                l.anchor
                    .as_mut()
                    .context("missing Inkling marker")?
                    .keep_before_marker(t)?;
            }
            l.lineage = Rc::clone(&t.state.lineage);
        } else {
            self.committed = None;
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
        Ok(Turn {
            owner: self,
            target: t,
            receipt,
            session,
            expected,
            controls: Sha256::digest(bytemuck::cast_slice(ids)).into(),
            media,
            anchor: None,
            pending: None,
        })
    }
}

struct Pending {
    ids: Vec<u32>,
    cue: Option<cue::Cue>,
    prompt_undo: Option<MmapMut>,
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
        if self.session.is_none() || self.receipt.preserved || self.anchor.is_some() {
            return Ok(());
        }
        let t = &*self.target;
        t.state.check(&t.slots, t.cursor)?;
        ensure!(
            self.pending.is_none() && self.media.iter().any(|s| s.start == t.cursor),
            "wrong Inkling image boundary"
        );
        self.anchor = Anchor::capture(t, self.owner.payload_quota(t, self.media.capacity()))?;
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
        let mut ids = Vec::new();
        if self.session.is_some() {
            ids.try_reserve_exact(t.capacity)?;
            ids.extend_from_slice(prompt);
            if !self.receipt.preserved && self.anchor.is_none() {
                self.anchor =
                    Anchor::capture(t, self.owner.payload_quota(t, self.media.capacity()))?;
            }
        }
        self.pending = Some(Pending {
            ids,
            cue: None,
            prompt_undo: None,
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
            if let Some(anchor) = &self.anchor {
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
                    publication = saved;
                }
            }
            pending
                .ids
                .extend_from_slice(&generated[..t.cursor - self.receipt.prompt]);
            // An empty thought leaves the live cursor one ASSISTANT beyond
            // the request. Persist the replayable prompt, not that longer
            // prefix. Only an exact live publication may suppress a later spill.
            if self
                .anchor
                .as_ref()
                .is_none_or(|a| a.layout.position != t.cursor)
            {
                let live = Prefix {
                    ids: &pending.ids,
                    media: &self.media,
                };
                if let Some(undo) = pending.prompt_undo {
                    let prompt = Prefix {
                        ids: &pending.ids[..self.receipt.prompt],
                        ..live
                    };
                    commit.persisted |= self
                        .owner
                        .save(
                            t,
                            session,
                            prompt,
                            Snapshot::BeforeCue(bytemuck::cast_slice(&undo[..])),
                        )?
                        .is_some();
                } else if !restored_cue {
                    publication = self.owner.save(t, session, live, Snapshot::Live)?;
                    commit.persisted |= publication.is_some();
                }
            }
            if self.receipt.preserved {
                self.anchor = self.owner.committed.take().and_then(|l| l.anchor);
            }
            let ledger = Ledger {
                session,
                ids: pending.ids,
                media: std::mem::take(&mut self.media),
                anchor: self.anchor.take(),
                lineage: Rc::clone(&t.state.lineage),
                live: t.prefix_key(),
                publication,
            };
            commit.anchor = ledger.parent();
            commit.retained_bytes = ledger.ids.capacity() * size_of::<u32>()
                + ledger.media.capacity() * size_of::<Stamp>()
                + ledger.anchor.as_ref().map_or(0, Anchor::bytes);
            self.owner.committed = Some(ledger);
        }
        Ok(commit)
    }
}
