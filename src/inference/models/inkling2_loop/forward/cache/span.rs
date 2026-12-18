//! Journal only live ring cells a causal prompt tile can overwrite. Keep
//! the older single-step trim point intact until all visits have finished.
use super::*;

pub(in super::super) struct Span {
    start: usize,
    end: usize,
    saved: Vec<u16>,
    history: Vec<usize>,
    previous: [u8; 32],
    prefix: [u8; 32],
}

impl Span {
    pub(in super::super) fn begin(
        t: &mut Target<'_>,
        mut inputs: impl ExactSizeIterator<Item = InputKey> + DoubleEndedIterator,
    ) -> Result<Self> {
        let start = t.cursor;
        let n = inputs.len();
        let end = start + n;
        let last = inputs.next_back().context("empty Inkling span")?;
        let previous = inputs.fold(t.state.prefix, |key, input| input.append(key));
        let prefix = last.append(previous);
        let cells = t
            .slots
            .iter()
            .flat_map(|s| s.overwritten(start, end))
            .flatten()
            .map(|r| r.len())
            .sum();
        let mut saved = allocate(cells)?;
        let mut history = Vec::with_capacity(t.slots.len());
        let mut planes = Vec::with_capacity(6);
        let trim = &mut t.state.staging;
        trim.clear();
        for slot in &mut t.slots {
            let bands = slot.overwritten(start, end);
            let undo = slot.regions(end - 1, true);
            // Appended cells aren't live yet. A displaced key or value at
            // the final step always predates the tile (tile <= KV window).
            // The last four writers may instead come from this tile.
            slot.destinations(end, false, &mut planes)?;
            for (i, ((plane, rs), r)) in planes.drain(..).zip(bands).zip(undo).enumerate() {
                for band in rs {
                    if !band.is_empty() {
                        saved.extend_from_slice(&plane[band]);
                    }
                }
                if i == 2 {
                    history.push(trim.len());
                }
                if i >= 2 && n > 4 {
                    trim.resize(trim.len() + r.len(), 0);
                } else if !r.is_empty() {
                    trim.extend_from_slice(&plane[r]);
                }
            }
        }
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
            row.history_at(rows - 5, &mut state.staging[self.history[index]..])?;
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
            slot.settle(self.start);
        }
        t.state.dirty = false;
        Ok(())
    }

    pub(in super::super) fn publish(self, t: &mut Target<'_>) {
        t.state.previous = Some(self.previous);
        t.state.prefix = self.prefix;
        std::mem::swap(&mut t.state.staging, &mut t.state.undo);
        t.cursor = self.end;
        for slot in &mut t.slots {
            slot.settle(self.end);
        }
        t.state.dirty = false;
    }
}
