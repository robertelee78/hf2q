//! Journal only live ring cells a causal prompt tile can overwrite. Keep
//! the older single-step trim point intact until all visits have finished.
use super::*;
use rayon::prelude::*;
use sequence::RING;

/// Where the rows of a slot that this tile itself displaced go in the journal.
struct Journal {
    at: usize,
    /// The tile is longer than the ring of keys and values, so theirs too.
    ring: bool,
}

pub(in super::super) struct Span {
    start: usize,
    end: usize,
    saved: Vec<u16>,
    history: Vec<Journal>,
    previous: [u8; 32],
    prefix: [u8; 32],
}

impl Span {
    pub(in super::super) fn begin(
        t: &mut Target<'_>,
        mut inputs: impl ExactSizeIterator<Item = InputKey> + DoubleEndedIterator,
        mut saved: Vec<u16>,
        borders: &mut [recovery::Border],
    ) -> Result<Self> {
        let start = t.cursor;
        let n = inputs.len();
        let end = start + n;
        let last = inputs.next_back().context("empty Inkling span")?;
        let mut previous = t.state.prefix;
        for (row, input) in (1..).zip(inputs) {
            previous = input.append(previous);
            for border in borders.iter_mut().filter(|b| b.rows == row) {
                border.prefix = previous;
            }
        }
        let prefix = last.append(previous);
        for border in borders.iter_mut().filter(|b| b.rows == n) {
            border.prefix = prefix;
        }
        let cells = t
            .slots
            .iter()
            .flat_map(|s| s.overwritten(start, end))
            .flatten()
            .map(|r| r.len())
            .sum();
        // Reused across the tiles of a prompt, so only the first one grows it.
        if saved.len() < cells {
            saved
                .try_reserve_exact(cells - saved.len())
                .context("Inkling history allocation")?;
        }
        saved.resize(cells, 0);
        let mut copies = Vec::with_capacity(4 * t.slots.len());
        let mut rest = saved.as_mut_slice();
        let mut history = Vec::with_capacity(t.slots.len());
        let mut planes = Vec::with_capacity(6);
        let trim = &mut t.state.staging;
        trim.clear();
        for slot in &mut t.slots {
            let bands = slot.overwritten(start, end);
            let undo = slot.regions(end - 1, true);
            let ring = n > slot.capacity();
            // Appended cells aren't live yet. What the final step displaced
            // may come from this tile: always for one of the four writers,
            // and for a key or value if the tile is longer than their ring.
            slot.destinations(end, false, &mut planes)?;
            for (i, ((plane, rs), r)) in planes.drain(..).zip(bands).zip(undo).enumerate() {
                let plane: &[u16] = plane;
                for band in rs {
                    if !band.is_empty() {
                        let (part, tail) = std::mem::take(&mut rest).split_at_mut(band.len());
                        rest = tail;
                        copies.push((part, &plane[band]));
                    }
                }
                if i == 2 {
                    let at = trim.len() - if ring { RING } else { 0 };
                    history.push(Journal { at, ring });
                }
                if (i >= 2 && n > 4) || (i < 2 && ring) {
                    trim.resize(trim.len() + r.len(), 0);
                } else if !r.is_empty() {
                    trim.extend_from_slice(&plane[r]);
                }
            }
        }
        copies
            .into_par_iter()
            .for_each(|(part, band)| part.copy_from_slice(band));
        t.state.dirty = true;
        Ok(Self {
            start,
            end,
            saved,
            history,
            previous,
            prefix,
        })
    }

    pub(in super::super) fn record(
        &self,
        index: usize,
        state: &mut State,
        row: &sequence::Row,
    ) -> Result<()> {
        let rows = self.end - self.start;
        if rows > 4 {
            let Journal { at, ring } = self.history[index];
            let mut dest = &mut state.staging[at..];
            if ring {
                let (front, rest) = dest.split_at_mut(RING);
                row.ring_at(rows - 1 - sequence::WINDOW, front)?;
                dest = rest;
            }
            row.history_at(rows - 5, dest)?;
        }
        Ok(())
    }

    /// The same for visits that left their rows in `trail`, by slot.
    pub(in super::super) fn keep(
        &self,
        slots: &[usize],
        state: &mut State,
        trail: &MlxBuffer,
    ) -> Result<()> {
        let width = trail.shape()[1];
        let trail = trail.as_slice::<u16>()?;
        for &slot in slots {
            let Journal { at, ring } = self.history[slot];
            let left = &trail[slot * width..(slot + 1) * width];
            let left = if ring { left } else { &left[RING..] };
            state.staging[at..at + left.len()].copy_from_slice(left);
        }
        Ok(())
    }

    pub(in super::super) fn abort(self, t: &mut Target<'_>) -> Result<()> {
        let mut planes = Vec::with_capacity(t.slots.len() * 6);
        let mut ranges = Vec::with_capacity(t.slots.len() * 6);
        for slot in &mut t.slots {
            ranges.extend(slot.overwritten(self.start, self.end));
            slot.destinations(self.start, false, &mut planes)?;
        }
        let mut src = self.saved.as_slice();
        for (plane, rs) in planes.into_iter().zip(ranges) {
            for band in rs {
                if !band.is_empty() {
                    let (data, rest) = src.split_at(band.len());
                    plane[band].copy_from_slice(data);
                    src = rest;
                }
            }
        }
        for slot in &mut t.slots {
            slot.clear(self.start, self.end)?;
            slot.settle(self.start);
        }
        t.state.dirty = false;
        Ok(())
    }

    /// Returns the undo storage for the next tile.
    pub(in super::super) fn publish(self, t: &mut Target<'_>) -> Vec<u16> {
        t.state.previous = Some(self.previous);
        t.state.prefix = self.prefix;
        std::mem::swap(&mut t.state.staging, &mut t.state.undo);
        t.cursor = self.end;
        for slot in &mut t.slots {
            slot.settle(self.end);
        }
        t.state.dirty = false;
        self.saved
    }
}
