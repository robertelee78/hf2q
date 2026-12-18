//! The local K/V rings and *all* convolution rings are destructive. Global
//! K/V is append-only below the anchor. Borrow only that prefix, never the
//! corresponding conv inputs. Disk images include the global rows as well.
use super::*;

/// An anonymous staging or retained owner consumes the very same grant as
/// Target::checkpoint. A short read, cancellation or preflight error unmaps it.
pub(super) struct Storage {
    pub(super) data: MmapMut,
    charge: usize,
    pool: Rc<Pool>,
}

pub(super) fn charge(t: &Target<'_>, bytes: usize) -> Result<usize> {
    let page = usize::try_from(t.admission().context("missing G2 grant")?.plan.page)?;
    bytes
        .checked_next_multiple_of(page)
        .and_then(|n| n.checked_add(page)) // owner and header
        .context("Inkling recovery extent overflow")
}

impl Storage {
    fn reserve(t: &Target<'_>, bytes: usize, quota: usize) -> Result<Option<Self>> {
        let pool = &t.state.pool;
        let Some(available) = pool.available.get().checked_sub(1) else {
            return Ok(None);
        };
        let charge = charge(t, bytes)?;
        if charge > quota {
            return Ok(None);
        }
        let data = MmapMut::map_anon(bytes)?;
        pool.available.set(available);
        Ok(Some(Self {
            data,
            charge,
            pool: Rc::clone(pool),
        }))
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        self.pool.available.set(self.pool.available.get() + 1);
    }
}

/// Every positive boundary has six nonempty planes per visit, in physical
/// order. Reconstruct the extent from the destination, not the disk header.
pub(super) struct Layout {
    pub(super) position: usize,
    pub(super) bytes: usize,
    pub(super) journal: usize,
    rings: usize,
    global: [bool; 48],
}

impl Layout {
    pub(super) fn at(t: &Target<'_>, position: usize) -> Result<Self> {
        ensure!(
            position > 0 && position <= t.capacity,
            "invalid Inkling boundary"
        );
        let mut global = [false; 48];
        let mut borrowed = 0usize;
        for v in VisitPlan::reference().0 {
            let index = v.cache_slot as usize;
            if v.global {
                global[index] = true;
                let kv = t.slots[index].regions(position, false)[0].len();
                borrowed = borrowed
                    .checked_add(kv.checked_mul(4).context("global KV extent")?)
                    .context("global KV sum")?;
            }
        }
        let bytes = elements(&t.slots, position, false)?
            .checked_mul(2)
            .context("history extent")?;
        Ok(Self {
            position,
            bytes,
            journal: elements(&t.slots, position - 1, true)?
                .checked_mul(2)
                .context("undo extent")?,
            rings: bytes
                .checked_sub(borrowed)
                .context("global KV exceeds history")?,
            global,
        })
    }

    fn borrowed(&self, plane: usize) -> bool {
        self.global[plane / 6] && plane % 6 < 2
    }

    /// The caller owns &Target throughout a capture or synchronous spill.
    /// No full global copy or async reader can outlive this borrow.
    pub(super) fn planes<'a>(&self, t: &'a Target<'_>) -> Result<Vec<&'a [u16]>> {
        ensure!(
            self.position <= t.cursor,
            "global prefix no longer resident"
        );
        let mut views = Vec::with_capacity(48 * 6);
        for slot in &t.slots {
            slot.capture(self.position, false, |p| views.push(p))?;
        }
        ensure!(views.len() == 48 * 6, "incomplete Inkling checkpoint");
        Ok(views)
    }

    pub(super) fn stage(&self, t: &Target<'_>, quota: usize) -> Result<Option<Storage>> {
        Storage::reserve(t, self.bytes, quota)
    }

    /// The authenticated journal was read into the inactive G2 staging root.
    /// install() binds *all* destinations before it writes anything.
    pub(super) fn apply(&self, t: &mut Target<'_>, image: &Storage, ids: &[u32]) -> Result<()> {
        ensure!(
            self.position == ids.len() && t.state.staging.len() * 2 == self.journal,
            "invalid Inkling restore boundary"
        );
        let before = key(t, &ids[..ids.len() - 1]);
        let prefix = extend(before, ids[ids.len() - 1]);
        install(
            &mut t.slots,
            self.position,
            false,
            bytemuck::cast_slice(&image.data[..]),
        )?;
        std::mem::swap(&mut t.state.undo, &mut t.state.staging);
        t.state.previous = Some(before);
        t.state.prefix = prefix;
        t.state.lineage = Rc::new(());
        t.cursor = self.position;
        Ok(())
    }
}

pub(super) struct Anchor {
    pub(super) layout: Layout,
    prefix: Hash,
    digest: Hash,
    image: Storage,
}

// This checksum never leaves the in-memory anchor. The archive authenticates
// the original byte stream separately. Keep chunk order independent of the
// Rayon pool size and cover the undo suffix, including a short final chunk.
fn anchor_digest(bytes: &[u8]) -> Hash {
    use rayon::prelude::*;
    const STRIPES: usize = 16;
    const MIN: usize = 1 << 20;
    if bytes.len() <= MIN {
        return Sha256::digest(bytes).into();
    }
    let stride = bytes.len().div_ceil(STRIPES).max(MIN);
    let mut hashes = [[0u8; 32]; STRIPES];
    let used = &mut hashes[..bytes.len().div_ceil(stride)];
    used.par_iter_mut()
        .zip_eq(bytes.par_chunks(stride))
        .for_each(|(hash, part)| {
            *hash = Sha256::digest(part).into();
        });
    Sha256::digest(used.as_flattened()).into()
}

impl Anchor {
    pub(super) fn capture(t: &Target<'_>, quota: usize) -> Result<Option<Self>> {
        let layout = Layout::at(t, t.cursor)?;
        ensure!(
            t.state.previous.is_some() && t.state.undo.len() * 2 == layout.journal,
            "missing Inkling last-logit undo"
        );
        let n = layout
            .rings
            .checked_add(layout.journal)
            .context("ring extent overflow")?;
        let Some(mut image) = Storage::reserve(t, n, quota)? else {
            return Ok(None);
        };
        let mut offset = 0;
        for (i, view) in layout.planes(t)?.into_iter().enumerate() {
            if !layout.borrowed(i) {
                let bytes = bytemuck::cast_slice(view);
                image.data[offset..offset + bytes.len()].copy_from_slice(bytes);
                offset += bytes.len();
            }
        }
        ensure!(offset == layout.rings, "wrong recovery ring extent");
        image.data[offset..].copy_from_slice(bytemuck::cast_slice(&t.state.undo));
        let digest = anchor_digest(&image.data);
        Ok(Some(Self {
            layout,
            prefix: t.prefix_key(),
            digest,
            image,
        }))
    }

    pub(super) fn bytes(&self) -> usize {
        self.image.charge
    }

    fn check(&self, t: &Target<'_>, ids: &[u32]) -> Result<()> {
        ensure!(
            self.layout.position == ids.len() && self.prefix == key(t, ids),
            "wrong Inkling anchor prefix"
        );
        ensure!(
            self.image.data.len() == self.layout.rings + self.layout.journal
                && anchor_digest(&self.image.data) == self.digest,
            "corrupt Inkling anchor"
        );
        Ok(())
    }
    // Called only by the ledger with the matching live lineage. Other ledgers
    // borrowing a longer prefix must become ineligible before divergent writes.
    pub(super) fn rewind(&self, t: &mut Target<'_>, ids: &[u32]) -> Result<()> {
        self.check(t, ids)?;
        let pos = self.layout.position;
        ensure!(t.cursor >= pos, "lost Inkling global prefix");
        let old = key(t, &ids[..pos - 1]);
        let mut dest = Vec::with_capacity(48 * 6);
        for slot in &mut t.slots {
            slot.destinations(pos, false, &mut dest)?;
        }
        ensure!(
            dest.len() == 48 * 6
                && dest
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !self.layout.borrowed(*i))
                    .map(|(_, d)| d.len() * 2)
                    .sum::<usize>()
                    == self.layout.rings,
            "wrong Inkling rewind layout"
        );
        let (rings, undo) = self.image.data.split_at(self.layout.rings);
        let mut src: &[u16] = bytemuck::cast_slice(rings);
        for (i, plane) in dest.into_iter().enumerate() {
            if !self.layout.borrowed(i) {
                let (part, rest) = src.split_at(plane.len());
                plane.copy_from_slice(part);
                src = rest;
            }
        }
        for slot in &mut t.slots {
            slot.settle(pos);
        }
        t.state.undo.clear();
        t.state.undo.extend_from_slice(bytemuck::cast_slice(undo));
        t.state.previous = Some(old);
        t.state.prefix = self.prefix;
        t.state.lineage = Rc::new(());
        t.cursor = pos;
        Ok(())
    }

    /// Assemble a complete, portable image from the saved rings and only
    /// the unmodified global rows below this prompt. Views, not another image.
    pub(super) fn spill<'a>(&'a self, t: &'a Target<'_>, ids: &[u32]) -> Result<Vec<&'a [u16]>> {
        self.check(t, ids)?;
        let mut views = self.layout.planes(t)?;
        let mut src: &[u16] = bytemuck::cast_slice(&self.image.data[..]);
        for (i, view) in views.iter_mut().enumerate() {
            if !self.layout.borrowed(i) {
                (*view, src) = src.split_at(view.len());
            }
        }
        views.push(src);
        Ok(views)
    }
}
