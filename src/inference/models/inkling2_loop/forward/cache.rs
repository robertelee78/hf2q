//! In-memory target state, not a persistence format. Native work completes
//! synchronously under &mut Target. A row is invisible until all 48 visits and
//! the head succeed; any earlier return restores only overwritten ring cells.
use super::*;
use memmap2::MmapMut;
use sha2::{Digest, Sha256};
use std::cell::Cell;

pub mod recovery;
pub(super) mod span;

fn extend(prefix: [u8; 32], token: u32) -> [u8; 32] {
    Sha256::new()
        .chain_update(prefix)
        .chain_update(token.to_le_bytes())
        .finalize()
        .into()
}

fn extend_image(prefix: [u8; 32], digest: [u8; 32]) -> [u8; 32] {
    Sha256::new()
        .chain_update(prefix)
        .chain_update(b"image-row/v2\0")
        .chain_update(digest)
        .finalize()
        .into()
}

impl InputKey {
    fn append(self, prefix: [u8; 32]) -> [u8; 32] {
        match self {
            Self::Text(id) => extend(prefix, id),
            Self::Image(hash) => extend_image(prefix, hash),
        }
    }
}

pub(super) struct Pool {
    available: Cell<usize>,
    lease: Option<admission::Lease>,
    /// Memory for the next saved positions, of those that ended or made ahead:
    /// the first write to each new page costs more than the copy itself. At
    /// most `SPARE`, and only what the grants of all lanes leave free.
    spare: RefCell<Vec<recovery::Spare>>,
    /// Bytes that saved positions use.
    used: Cell<usize>,
    grant: usize,
    /// Tile buffers that nobody reads with, for the next prompt. Admission
    /// counts one set for each lane, and the wider one once.
    pub(super) space: RefCell<Option<Box<tile::Space>>>,
}

impl Pool {
    pub(super) fn new(lease: Option<admission::Lease>, lanes: usize) -> Rc<Self> {
        let plan = lease.as_ref().map(|lease| &lease.report.plan);
        // Beside the images each lane keeps the IDs of a retained and a pending
        // prompt, 8 bytes a token, and what names their pictures: a stamp takes
        // less than 32 bytes for each of its tokens.
        let grant = plan.map_or(0, |plan| {
            let names = 2 * (4 + 32) * plan.capacity as u64;
            plan.checkpoint_bytes().saturating_sub(names)
        });
        Rc::new(Self {
            spare: RefCell::default(),
            used: Cell::new(0),
            grant: usize::try_from(grant).map_or(0, |grant| grant.saturating_mul(lanes)),
            // One more for the candidate from the disk of the lane at work.
            available: Cell::new(lanes * (1 + recovery::TRAIL) + 1),
            lease,
            space: RefCell::default(),
        })
    }

    pub(super) fn plan(&self) -> Option<&admission::Plan> {
        self.lease.as_ref().map(|lease| &lease.report.plan)
    }
}

pub(super) struct State {
    origin: [u8; 32],
    prefix: [u8; 32],
    // A compact K1 anchor borrows append-only global rows only within this
    // exact lane incarnation. Replacing or shortening history revokes it.
    lineage: Rc<()>,
    // Keep the previous trim point until its successor actually publishes.
    previous: Option<[u8; 32]>,
    undo: Vec<u16>,
    staging: Vec<u16>,
    dirty: bool,
    pub(super) pool: Rc<Pool>,
}

fn allocate(elements: usize) -> Result<Vec<u16>> {
    let mut data = Vec::new();
    data.try_reserve_exact(elements)
        .context("Inkling history allocation")?;
    Ok(data)
}

fn elements(slots: &[Slot], position: usize, undo: bool) -> Result<usize> {
    slots
        .iter()
        .try_fold(0usize, |n, slot| {
            n.checked_add(slot.history_len(position, undo))
        })
        .context("Inkling history size overflow")
}

fn install(slots: &mut [Slot], position: usize, undo: bool, mut data: &[u16]) -> Result<()> {
    // Bind every typed mutable view before touching the first byte. No native
    // calls or fallible operations remain in the copy/publish phase.
    let mut dest = Vec::with_capacity(slots.len() * 6);
    for slot in &mut *slots {
        slot.destinations(position, undo, &mut dest)?;
    }
    ensure!(
        dest.iter().map(|x| x.len()).sum::<usize>() == data.len(),
        "wrong Inkling image extent"
    );
    for plane in dest {
        let (src, rest) = data.split_at(plane.len());
        plane.copy_from_slice(src);
        data = rest;
    }
    for slot in slots {
        slot.settle(position);
    }
    Ok(())
}

impl State {
    pub(super) fn new(
        pool: Rc<Pool>,
        bank: &Bank<'_>,
        capacity: usize,
        valid: usize,
        slots: &[Slot],
    ) -> Result<Self> {
        // Not the context size: it follows the free memory of each start, and a
        // saved conversation holds only the rows it used.
        let mut key = Sha256::new().chain_update(b"inkling2_loop/text/bf16-kv/f32-head/no-draft/");
        if let Some(plan) = &bank.glp {
            key.update(b"glp/v1\0");
            key.update(plan.envelope.cache_identity());
        } else {
            key.update(b"no-modifiers/v1\0");
        }
        let mut key = key
            .chain_update(
                pool.lease
                    .as_ref()
                    .map_or(Target::ARITHMETIC, |lease| lease.report.arithmetic),
            )
            .chain_update([0])
            .chain_update(&bank.identity)
            .chain_update(valid.to_le_bytes());
        for v in VisitPlan::reference().0 {
            for x in [v.physical, v.pass, v.cache_slot, u32::from(v.global)] {
                key.update(x.to_le_bytes());
            }
        }
        let origin = key.finalize().into();
        let n = elements(slots, capacity - 1, true)?;
        Ok(Self {
            origin,
            prefix: origin,
            lineage: Rc::new(()),
            previous: None,
            undo: allocate(n)?,
            staging: allocate(n)?,
            dirty: false,
            pool,
        })
    }

    pub(super) fn admission(&self) -> Option<&admission::Report> {
        self.pool.lease.as_ref().map(|lease| &lease.report)
    }

    pub(super) fn check(&self, slots: &[Slot], position: usize) -> Result<()> {
        ensure!(!self.dirty, "unsettled Inkling submission; discard lane");
        for visit in VisitPlan::reference().0 {
            ensure!(
                slots[visit.cache_slot as usize].matches(visit, position),
                "visit owner or cursor mismatch: {visit:?} at {position}"
            );
        }
        Ok(())
    }

    pub(super) fn begin(&mut self, slots: &[Slot], position: usize) -> Result<()> {
        self.staging.clear();
        for slot in slots {
            slot.capture(position, true, |part| self.staging.extend_from_slice(part))?;
        }
        self.dirty = true;
        Ok(())
    }

    pub(super) fn abort(&mut self, slots: &mut [Slot], position: usize) -> Result<()> {
        install(slots, position, true, &self.staging)?;
        for slot in slots {
            slot.clear(position, position + 1)?;
        }
        self.dirty = false;
        Ok(())
    }

    pub(super) fn publish(&mut self, slots: &mut [Slot], position: &mut usize, input: InputKey) {
        self.previous = Some(self.prefix);
        self.prefix = input.append(self.prefix);
        std::mem::swap(&mut self.staging, &mut self.undo);
        *position += 1;
        for slot in slots {
            slot.settle(*position);
        }
        self.dirty = false;
    }
}

impl Target<'_> {
    pub fn position(&self) -> usize {
        self.cursor
    }

    pub fn prefix_key(&self) -> [u8; 32] {
        self.state.prefix
    }

    /// Commit one token at a time; a failed native row leaves position() at
    /// the first uncommitted token. Invalid spans are rejected as a whole.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        let (&last, prefix) = tokens.split_last().context("empty Inkling prefill")?;
        ensure!(
            tokens.len() <= self.capacity - self.cursor,
            "Inkling context exhausted"
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < self.valid),
            "padding or invalid Inkling token"
        );
        for &token in prefix {
            self.step(token, false)?;
        }
        self.token(last)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.state.check(&self.slots, self.cursor)?;
        for slot in &mut self.slots {
            slot.settle(0);
        }
        self.cursor = 0;
        self.forget_drafts();
        self.state.prefix = self.state.origin;
        self.state.lineage = Rc::new(());
        self.state.previous = None;
        Ok(())
    }

    /// The journal retains one exact predecessor, including evicted local KV
    /// and raw conv inputs. Older prefixes require a checkpoint or cold replay.
    pub fn trim(&mut self, position: usize) -> Result<()> {
        self.state.check(&self.slots, self.cursor)?;
        if position == self.cursor {
            return Ok(());
        }
        ensure!(
            self.cursor.checked_sub(1) == Some(position),
            "trim requires checkpoint or replay"
        );
        let prefix = self
            .state
            .previous
            .context("no undo after restore or trim; replay required")?;
        install(&mut self.slots, position, true, &self.state.undo)?;
        self.cursor = position;
        self.rewind_drafts();
        self.state.prefix = prefix;
        self.state.lineage = Rc::new(());
        self.state.previous = None;
        Ok(())
    }
}
