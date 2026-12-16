//! ADR-070 G3: serial, text-only B2 control. A Turn exclusively owns both
//! the lane and publication rights. Dropping it abandons only its pending
//! capture; never advertise a speculative, cancelled or unconsumed tail.
use super::{elements, extend, install, MmapMut, Pool, Rc, Row, Target, VisitPlan, VOCAB};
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
mod cue;
mod image;
#[cfg(test)]
mod proof;

pub use archive::Archive;
use image::{Anchor, Layout};

type Hash = [u8; 32];

fn key(t: &Target<'_>, ids: &[u32]) -> Hash {
    ids.iter().copied().fold(t.state.origin, extend)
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
fn identity(model: &str, origin: Hash, capacity: usize) -> Result<Vec<u8>> {
    let visits = VisitPlan::reference()
        .0
        .map(|v| [v.physical, v.pass, v.cache_slot, u32::from(v.global)]);
    Ok(serde_json::to_vec(&serde_json::json!({
        "schema":"hf2q.inkling2_loop.recovery.v1", "model":model,
        "source":REPO, "revision":REVISION, "value_mode":INKLING_PROFILE,
        "arithmetic":Target::ARITHMETIC, "origin":hex::encode(origin),
        "tokenizer":[asset_lock("tokenizer.json")["sha256"],
            asset_lock("tokenizer_config.json")["sha256"], asset_lock("tiktoken/tokenizer.model")["sha256"]],
        "renderer":"inkling2-native-s1-v1", "template":asset_lock("chat_template.jinja")["sha256"],
        "capacity":capacity, "visits":visits.as_slice(),
        "kv":"bf16-le/physical/8x128/global-full/local-1024",
        "conv":"bf16-le/4-raw-rings/4x[1024,1024,2304,2304]",
        "head":"T-eager-bf16-projection/f32-softcap30/200058",
        "decoder":"serial-target", "draft":null, "draft_state":null, "capture_state":null,
        "projector":null, "image_digest":null, "image_positions":null,
        "glp_bytes":null, "glp_sites":null, "glp_dose":null,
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
    session: Hash,
    lineage: Rc<()>,
    ids: Vec<u32>,
    live: Hash,
    anchor: Option<Anchor>,
}

impl Ledger {
    fn current(&self, t: &Target<'_>) -> bool {
        Rc::ptr_eq(&self.lineage, &t.state.lineage)
            && self.ids.len() == t.cursor
            && self.live == t.prefix_key()
    }

    fn parent(&self) -> usize {
        self.anchor.as_ref().map_or(0, |a| a.layout.position)
    }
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
            "only the G2 serial text target can resume"
        );
        Ok(Self {
            origin: t.state.origin,
            identity: identity(t.identity(), t.state.origin, t.capacity)?,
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
        self.archive = Some(archive);
    }

    fn payload_quota(&self, t: &Target<'_>) -> usize {
        // Live and pending exact IDs may coexist. Both lengths are bounded by
        // the admitted (<= 2^20) context. Storage also charges a metadata page.
        self.quota.saturating_sub(2 * t.capacity * size_of::<u32>())
    }

    /// Before moving this session off its slot, callers can also persist the
    /// live (post-decode) boundary. Never spill a cancelled request's writes.
    pub fn spill(&self, t: &Target<'_>) -> Result<bool> {
        t.state.check(&t.slots, t.cursor)?;
        let Some(l) = self.committed.as_ref().filter(|l| l.current(t)) else {
            return Ok(false);
        };
        self.save(t, l.session, &l.ids, None)
    }

    fn save(
        &self,
        t: &Target<'_>,
        session: Hash,
        ids: &[u32],
        anchor: Option<&Anchor>,
    ) -> Result<bool> {
        let Some(archive) = &self.archive else {
            return Ok(false);
        };
        match archive.save(t, &self.identity, session, ids, anchor) {
            Err(err) if err.is::<std::io::Error>() || err.is::<rustix::io::Errno>() => {
                tracing::warn!(%err, "Inkling archive unavailable; retaining in memory only");
                Ok(false)
            }
            result => result,
        }
    }

    fn disk(&self, t: &mut Target<'_>, session: Hash, ids: &[u32], minimum: usize) -> Result<bool> {
        let Some(archive) = &self.archive else {
            return Ok(false);
        };
        let quota = self.payload_quota(t);
        let found = match archive.find(t, &self.identity, session, ids, quota, minimum) {
            Ok(found) => found,
            Err(err) => {
                tracing::warn!(%err, "Inkling archive miss");
                return Ok(false);
            }
        };
        let Some((layout, image)) = found else {
            return Ok(false);
        };
        layout.apply(t, &image, &ids[..layout.position])?;
        Ok(true)
    }

    /// An image job can displace text but must never publish a text ledger.
    pub(crate) fn displace(&mut self, t: &mut Target<'_>) -> Result<()> {
        self.spill(t)?;
        self.committed = None;
        t.reset()
    }

    fn session_key(&self, t: &Target<'_>, session: Option<&str>) -> Option<Hash> {
        session
            .filter(|_| self.payload_quota(t) > 0)
            .map(|name| Sha256::digest(name.as_bytes()).into())
    }

    /// Rank idle slots using only state that resume can actually install.
    pub(crate) fn rank(&self, t: &Target<'_>, session: Option<&str>, ids: &[u32]) -> (usize, bool) {
        let (source, lcp, parent) = self.lookup(t, self.session_key(t, session), ids);
        let matched = match source {
            Source::Live | Source::Predecessor => lcp,
            Source::Ancestor => parent,
            _ => 0,
        };
        (
            matched.min(ids.len().saturating_sub(1)),
            self.committed.is_none(),
        )
    }

    fn lookup(&self, t: &Target<'_>, session: Option<Hash>, ids: &[u32]) -> (Source, usize, usize) {
        let old = self
            .committed
            .as_ref()
            .filter(|l| Some(l.session) == session && Rc::ptr_eq(&l.lineage, &t.state.lineage));
        let parent = old.map_or(0, Ledger::parent);
        let live = old.filter(|l| l.current(t));
        let lcp = live.map_or(0, |l| {
            l.ids.iter().zip(ids).take_while(|(a, b)| a == b).count()
        });
        let source = if live.is_some() && lcp == t.position() {
            Source::Live
        } else if live.is_some()
            && lcp > 0
            && lcp + 1 == t.position()
            && lcp < ids.len()
            && t.state.previous.is_some()
        {
            Source::Predecessor
        } else if parent > 0 && old.is_some_and(|l| ids.starts_with(&l.ids[..parent])) {
            Source::Ancestor
        } else {
            Source::Cold
        };
        (source, lcp, parent)
    }

    pub fn resume<'a, 'd>(
        &'a mut self,
        t: &'a mut Target<'d>,
        session: Option<&str>,
        ids: &[u32],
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
        text(ids)?;
        let session = self.session_key(t, session);
        let (mut source, lcp, parent) = self.lookup(t, session, ids);
        // ADR-068 D/H: full-live appends never replace a usable common
        // parent. For a divergent rewind spill *before* the first write, or
        // preserve that parent even on successful seed-only completion.
        let spilled = source != Source::Live && self.spill(t)?;
        match source {
            Source::Live => (),
            Source::Predecessor => t.trim(lcp)?,
            Source::Ancestor => {
                let anchor = self
                    .committed
                    .as_ref()
                    .and_then(|l| l.anchor.as_ref())
                    .context("missing Inkling ancestor")?;
                anchor.rewind(t, &ids[..parent])?;
                // A previously displaced branch may match more than this
                // ancestor. Keep the validated ancestor *installed* as the
                // fallback, freeing its host grant before staging a candidate.
                if spilled {
                    self.committed = None;
                    let conversation = session.context("missing Inkling fork session")?;
                    if self.disk(t, conversation, ids, parent)? {
                        source = Source::Disk;
                    }
                }
            }
            Source::Cold => {
                // Neither the old global history nor its rings are reusable.
                // Release that grant *before* attempting a disk allocation.
                self.committed = None;
                if let Some(session) = session.filter(|_| self.archive.is_some()) {
                    if self.disk(t, session, ids, 0)? {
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
        let expected = key(t, ids);
        Ok(Turn {
            owner: self,
            target: t,
            receipt,
            session,
            expected,
            pending: None,
        })
    }
}

struct Pending {
    ids: Vec<u32>,
    anchor: Option<Anchor>,
    cue: Option<cue::Cue>,
}

#[must_use = "dropping the turn cancels its capture"]
pub struct Turn<'a, 'd> {
    owner: &'a mut Recovery,
    target: &'a mut Target<'d>,
    receipt: Receipt,
    session: Option<Hash>,
    expected: Hash,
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
                && key(t, prompt) == self.expected,
            "Inkling prefill does not match the requested prompt"
        );
        let mut ids = Vec::new();
        let mut anchor = None;
        if self.session.is_some() {
            ids.try_reserve_exact(t.capacity)?;
            ids.extend_from_slice(prompt);
            if !self.receipt.preserved {
                anchor = Anchor::capture(t, self.owner.payload_quota(t))?;
            }
        }
        self.pending = Some(Pending {
            ids,
            anchor,
            cue: None,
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
        ensure!(
            (fed..=fed + 1).contains(&generated.len())
                && generated[..fed].iter().copied().fold(self.expected, extend) == t.prefix_key(),
            "Inkling continuation differs from executed tokens"
        );
        // Validate the entire executed tail before discarding any of it.
        if let Some(cue) = pending.cue.take() {
            cue.restore(t, self.expected, generated)?;
        }
        let mut commit = Commit {
            cursor: t.cursor,
            anchor: 0,
            retained_bytes: 0,
            persisted: false,
        };
        if let Some(session) = self.session {
            if let Some(anchor) = &pending.anchor {
                commit.persisted = self.owner.save(t, session, &pending.ids, Some(anchor))?;
            }
            if self.receipt.preserved {
                pending.anchor = self.owner.committed.take().and_then(|l| l.anchor);
            }
            pending
                .ids
                .extend_from_slice(&generated[..t.cursor - self.receipt.prompt]);
            let ledger = Ledger {
                session,
                ids: pending.ids,
                anchor: pending.anchor,
                lineage: Rc::clone(&t.state.lineage),
                live: t.prefix_key(),
            };
            commit.anchor = ledger.parent();
            commit.retained_bytes = ledger.ids.capacity() * size_of::<u32>()
                + ledger.anchor.as_ref().map_or(0, Anchor::bytes);
            self.owner.committed = Some(ledger);
        }
        Ok(commit)
    }
}
