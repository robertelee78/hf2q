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
        .chain_update(b"image-row/v1\0")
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
}

impl Pool {
    pub(super) fn new(lease: Option<admission::Lease>, lanes: usize) -> Rc<Self> {
        Rc::new(Self {
            available: Cell::new(lanes * (1 + recovery::TRAIL)),
            lease,
        })
    }

    pub(super) fn plan(&self) -> Option<&admission::Plan> {
        self.lease.as_ref().map(|lease| &lease.report.plan)
    }
}

pub struct Checkpoint {
    origin: [u8; 32],
    prefix: [u8; 32],
    position: usize,
    // A snapshot may span GiB. Unmap on drop rather than leave freed
    // history in the host allocator's large-object cache after lease expiry.
    data: MmapMut,
    digest: [u8; 32],
    pool: Rc<Pool>,
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        self.pool.available.set(self.pool.available.get() + 1);
    }
}

impl Checkpoint {
    fn hash(&self) -> [u8; 32] {
        Sha256::new()
            .chain_update(self.origin)
            .chain_update(self.prefix)
            .chain_update(self.position.to_le_bytes())
            .chain_update(&self.data[..])
            .finalize()
            .into()
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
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
            .chain_update(capacity.to_le_bytes())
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
        self.state.prefix = prefix;
        self.state.lineage = Rc::new(());
        self.state.previous = None;
        Ok(())
    }

    pub fn checkpoint(&self, max_bytes: usize) -> Result<Checkpoint> {
        self.state.check(&self.slots, self.cursor)?;
        let pool = &self.state.pool;
        let available = pool
            .available
            .get()
            .checked_sub(1)
            .context("Inkling checkpoint quota exhausted")?;
        let n = elements(&self.slots, self.cursor, false)?;
        let bytes = n
            .checked_mul(2)
            .and_then(|b| b.checked_add(size_of::<Checkpoint>()))
            .context("checkpoint size overflow")?;
        ensure!(
            bytes <= max_bytes,
            "Inkling checkpoint requires {bytes} bytes"
        );
        let mut data = MmapMut::map_anon(n * 2).context("Inkling checkpoint allocation")?;
        let mut offset = 0;
        for slot in &self.slots {
            slot.capture(self.cursor, false, |part| {
                let bytes = bytemuck::cast_slice(part);
                data[offset..offset + bytes.len()].copy_from_slice(bytes);
                offset += bytes.len();
            })?;
        }
        pool.available.set(available);
        let mut image = Checkpoint {
            origin: self.state.origin,
            prefix: self.state.prefix,
            position: self.cursor,
            data,
            digest: [0; 32],
            pool: Rc::clone(pool),
        };
        image.digest = image.hash();
        Ok(image)
    }

    /// expected is the independently retained prefix key, not an assertion
    /// obtained by reading the proposed image.
    pub fn restore(&mut self, expected: [u8; 32], image: &Checkpoint) -> Result<()> {
        self.state.check(&self.slots, self.cursor)?;
        ensure!(
            image.origin == self.state.origin
                && image.prefix == expected
                && image.position <= self.capacity,
            "incompatible Inkling checkpoint"
        );
        ensure!(
            image.data.len() == elements(&self.slots, image.position, false)? * 2
                && image.hash() == image.digest,
            "corrupt Inkling checkpoint"
        );
        install(
            &mut self.slots,
            image.position,
            false,
            bytemuck::cast_slice(&image.data),
        )?;
        self.cursor = image.position;
        self.state.prefix = expected;
        self.state.lineage = Rc::new(());
        self.state.previous = None;
        Ok(())
    }
}
