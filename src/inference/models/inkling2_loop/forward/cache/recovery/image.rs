//! The local K/V rings and *all* convolution rings are destructive. Global
//! K/V is append-only below the anchor. Borrow only that prefix, never the
//! corresponding conv inputs. Disk images include the global rows as well.
use super::*;
use rayon::prelude::*;

/// An anonymous staging or retained image. A short read, cancellation or
/// preflight error unmaps it.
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
    pub(super) fn reserve(
        t: &Target<'_>,
        bytes: usize,
        quota: usize,
        fresh: Option<MmapMut>,
    ) -> Result<Option<Self>> {
        let pool = &t.state.pool;
        let Some(available) = pool.available.get().checked_sub(1) else {
            return Ok(None);
        };
        let charge = charge(t, bytes)?;
        if charge > quota {
            return Ok(None);
        }
        let data = match fresh.filter(|data| data.len() == bytes) {
            Some(data) => data,
            None => MmapMut::map_anon(bytes)?,
        };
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

/// Memory for the next capture, made while the GPU reads the tile before it.
/// The first write to each new page costs more than the copy itself.
pub(super) struct Fresh(std::sync::mpsc::Receiver<MmapMut>);

impl Fresh {
    pub(super) fn start(bytes: usize) -> Self {
        let (send, receive) = std::sync::mpsc::channel();
        rayon::spawn(move || {
            if let Ok(mut data) = MmapMut::map_anon(bytes) {
                data.chunks_mut(4096).for_each(|page| page[0] = 0);
                let _ = send.send(data);
            }
        });
        Self(receive)
    }

    fn take(self) -> Option<MmapMut> {
        self.0.recv().ok()
    }
}

/// Every positive boundary has six nonempty planes per visit, in physical
/// order. Reconstruct the extent from the destination, not the disk header.
pub(super) struct Layout {
    pub(super) position: usize,
    pub(super) bytes: usize,
    pub(super) journal: usize,
    pub(super) rings: usize,
    pub(super) global: [bool; 48],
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
        Storage::reserve(t, self.bytes, quota, None)
    }

    /// The authenticated journal was read into the inactive G2 staging root.
    /// install() binds *all* destinations before it writes anything.
    pub(super) fn apply(
        &self,
        t: &mut Target<'_>,
        image: &Storage,
        input: Prefix<'_>,
    ) -> Result<()> {
        ensure!(
            self.position == input.ids.len() && t.state.staging.len() * 2 == self.journal,
            "invalid Inkling restore boundary"
        );
        let (before, prefix) = input.keys(t.state.origin);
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
        t.forget_drafts();
        Ok(())
    }
}

pub(super) struct Anchor {
    pub(super) layout: Layout,
    // Once the marker moves, the same compact rings plus their journal
    // encode the preceding text. Only that shorter global prefix is borrowed.
    pub(super) pre_marker: bool,
    prefix: Hash,
    digest: Hash,
    image: Storage,
}

impl Drop for Anchor {
    // Unmapping takes milliseconds, which the next prompt need not wait.
    fn drop(&mut self) {
        if let Ok(empty) = MmapMut::map_anon(1) {
            let data = std::mem::replace(&mut self.image.data, empty);
            rayon::spawn(move || drop(data));
        }
    }
}

// This checksum never leaves the in-memory anchor. The archive authenticates
// the original byte stream separately. Keep chunk order independent of the
// Rayon pool size and cover the undo suffix, including a short final chunk.
fn anchor_digest(bytes: &[u8]) -> Hash {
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
    /// The size of an image of `position`.
    pub(super) fn charge(t: &Target<'_>, position: usize) -> Result<usize> {
        let layout = Layout::at(t, position)?;
        charge(t, layout.rings + layout.journal)
    }

    /// What every image holds once the rings are full.
    pub(super) fn extent(t: &Target<'_>, position: usize) -> Result<usize> {
        let layout = Layout::at(t, position)?;
        Ok(layout.rings + layout.journal)
    }

    pub(super) fn capture(
        t: &Target<'_>,
        quota: usize,
        fresh: Option<Fresh>,
    ) -> Result<Option<Self>> {
        let layout = Layout::at(t, t.cursor)?;
        ensure!(
            t.state.previous.is_some() && t.state.undo.len() * 2 == layout.journal,
            "missing Inkling last-logit undo"
        );
        let n = layout
            .rings
            .checked_add(layout.journal)
            .context("ring extent overflow")?;
        let Some(mut image) = Storage::reserve(t, n, quota, fresh.and_then(Fresh::take))? else {
            return Ok(None);
        };
        let mut rest = &mut image.data[..];
        let mut copies = Vec::with_capacity(48 * 6);
        for (i, view) in layout.planes(t)?.into_iter().enumerate() {
            if !layout.borrowed(i) {
                let bytes: &[u8] = bytemuck::cast_slice(view);
                let (part, after) = rest.split_at_mut(bytes.len());
                copies.push((part, bytes));
                rest = after;
            }
        }
        ensure!(rest.len() == layout.journal, "wrong recovery ring extent");
        rest.copy_from_slice(bytemuck::cast_slice(&t.state.undo));
        copies
            .into_par_iter()
            .for_each(|(part, bytes)| part.copy_from_slice(bytes));
        Ok(Some(Self::of(layout, t.prefix_key(), image)))
    }

    pub(super) fn of(layout: Layout, prefix: Hash, image: Storage) -> Self {
        Self {
            layout,
            pre_marker: false,
            prefix,
            digest: anchor_digest(&image.data),
            image,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.image.charge
    }

    pub(super) fn position(&self) -> usize {
        self.layout.position - usize::from(self.pre_marker)
    }

    pub(super) fn keep_before_marker(&mut self, t: &Target<'_>) -> Result<()> {
        ensure!(
            t.cursor + 1 == self.layout.position && extend(t.prefix_key(), IMAGE) == self.prefix,
            "wrong Inkling marker predecessor"
        );
        self.prefix = t.prefix_key();
        self.pre_marker = true;
        Ok(())
    }

    fn check(&self, t: &Target<'_>, input: Prefix<'_>) -> Result<Hash> {
        ensure!(
            self.position() == input.ids.len(),
            "wrong Inkling anchor length"
        );
        let (before, prefix) = input.keys(t.state.origin);
        ensure!(self.prefix == prefix, "wrong Inkling anchor prefix");
        ensure!(
            self.image.data.len() == self.layout.rings + self.layout.journal
                && anchor_digest(&self.image.data) == self.digest,
            "corrupt Inkling anchor"
        );
        Ok(before)
    }
    // Called only by the ledger with the matching live lineage. Other ledgers
    // borrowing a longer prefix must become ineligible before divergent writes.
    pub(super) fn rewind(&self, t: &mut Target<'_>, input: Prefix<'_>) -> Result<()> {
        let old = self.check(t, input)?;
        let pos = self.position();
        ensure!(t.cursor >= pos, "lost Inkling global prefix");
        let mut dest = Vec::with_capacity(48 * 6);
        let apply_undo = self.pre_marker && self.layout.journal != 0;
        let mut overwritten = Vec::with_capacity(if apply_undo { 48 * 6 } else { 0 });
        for slot in &mut t.slots {
            if apply_undo {
                overwritten.extend(slot.regions(pos, true));
            }
            slot.destinations(self.layout.position, false, &mut dest)?;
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
        for (i, plane) in dest.iter_mut().enumerate() {
            if !self.layout.borrowed(i) {
                let (part, rest) = src.split_at(plane.len());
                plane.copy_from_slice(part);
                src = rest;
            }
        }
        t.state.undo.clear();
        if self.pre_marker {
            // Apply the marker's destructive writes in reverse before publishing
            // any cursor. There is no second undo for a last-logit replay.
            let mut src: &[u16] = bytemuck::cast_slice(undo);
            for (plane, range) in dest.into_iter().zip(overwritten) {
                let (part, rest) = src.split_at(range.len());
                plane[range].copy_from_slice(part);
                src = rest;
            }
            t.state.previous = None;
        } else {
            t.state.undo.extend_from_slice(bytemuck::cast_slice(undo));
            t.state.previous = Some(old);
        }
        for slot in &mut t.slots {
            slot.settle(pos);
        }
        t.state.prefix = self.prefix;
        t.state.lineage = Rc::new(());
        t.cursor = pos;
        t.rewind_drafts();
        Ok(())
    }

    /// Bring another lane to this position. `from` keeps all it has.
    pub(super) fn copy(
        &self,
        from: &Target<'_>,
        t: &mut Target<'_>,
        input: Prefix<'_>,
    ) -> Result<()> {
        let mut views = self.spill(from, input)?;
        let undo = views.pop().context("missing Inkling journal")?;
        let mut dest = Vec::with_capacity(views.len());
        for slot in &mut t.slots {
            slot.destinations(self.layout.position, false, &mut dest)?;
        }
        ensure!(
            dest.iter()
                .map(|d| d.len())
                .eq(views.iter().map(|v| v.len())),
            "wrong Inkling copy layout"
        );
        dest.into_par_iter()
            .zip(views)
            .flat_map(|(dest, view)| dest.par_chunks_mut(1 << 20).zip(view.par_chunks(1 << 20)))
            .for_each(|(dest, view)| dest.copy_from_slice(view));
        let (before, prefix) = input.keys(t.state.origin);
        t.state.undo.clear();
        t.state.undo.extend_from_slice(undo);
        t.state.previous = Some(before);
        t.state.prefix = prefix;
        t.state.lineage = Rc::new(());
        t.cursor = self.layout.position;
        t.forget_drafts();
        for slot in &mut t.slots {
            slot.settle(t.cursor);
        }
        Ok(())
    }

    /// Assemble a complete, portable image from the saved rings and only
    /// the unmodified global rows below this prompt. Views, not another image.
    pub(super) fn spill<'a>(
        &'a self,
        t: &'a Target<'_>,
        input: Prefix<'_>,
    ) -> Result<Vec<&'a [u16]>> {
        ensure!(!self.pre_marker, "missing Inkling spill journal");
        self.check(t, input)?;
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
