use super::*;
use std::ops::Range;

/// Checkpoints store the live portion of each ring in physical order. The
/// absolute position uniquely determines both its origin and its write index.
/// An undo record needs only the live rows a one-token submission overwrites.
fn region(rows: usize, width: usize, position: usize, undo: bool) -> Range<usize> {
    if !undo {
        0..rows.min(position) * width
    } else if position < rows {
        0..0
    } else {
        let start = position % rows * width;
        start..start + width
    }
}

// Only physical cells live at `at` and overwritten by [at, until) need
// rollback. A global cache cannot wrap; a long decode can lap a local ring.
fn overwritten(rows: usize, width: usize, at: usize, until: usize) -> [Range<usize>; 2] {
    let valid = at.min(rows);
    let first = at % rows;
    let end = first + (until - at).min(rows);
    [
        first * width..end.min(valid) * width,
        0..end.saturating_sub(rows).min(valid) * width,
    ]
}

impl Slot {
    /// Zero the cells that a dropped [at, until) appended. Wide attention
    /// reads whole blocks, and a zero weight does not hide a NaN beyond the end.
    pub(in super::super) fn clear(&mut self, at: usize, until: usize) -> Result<()> {
        let rows = self.capacity();
        for plane in [&mut self.keys, &mut self.values] {
            plane.as_logical_mut_slice::<u16>()?[at.min(rows) * KV..until.min(rows) * KV].fill(0);
        }
        Ok(())
    }

    /// The same for the rest of the block that a tile at `at` starts in. It may
    /// hold anything: the room for a context is not filled when it is made.
    pub(in super::super) fn pad(&mut self, at: usize) -> Result<()> {
        if self.owner.global {
            self.clear(at, at.next_multiple_of(wide::BLOCK))?;
        }
        Ok(())
    }

    pub(in super::super) fn overwritten(&self, at: usize, until: usize) -> [[Range<usize>; 2]; 6] {
        let k = KV;
        let kv = overwritten(self.capacity(), k, at, until);
        let input = overwritten(4, k, at, until);
        let output = overwritten(4, WIDTH, at, until);
        [kv.clone(), kv, input.clone(), input, output.clone(), output]
    }

    pub(in super::super) fn matches(&self, visit: Visit, position: usize) -> bool {
        self.owner == visit && self.cursor == position && self.pending.is_none()
    }

    pub(in super::super) fn settle(&mut self, position: usize) {
        self.cursor = position;
        self.pending = None;
    }

    pub(in super::super) fn regions(&self, position: usize, undo: bool) -> [Range<usize>; 6] {
        let k = KV;
        let kv = region(self.capacity(), k, position, undo);
        let input = region(4, k, position, undo);
        let output = region(4, WIDTH, position, undo);
        [kv.clone(), kv, input.clone(), input, output.clone(), output]
    }

    pub(in super::super) fn history_len(&self, position: usize, undo: bool) -> usize {
        self.regions(position, undo).iter().map(|r| r.len()).sum()
    }

    pub(in super::super) fn capture<'a>(
        &'a self,
        position: usize,
        undo: bool,
        mut append: impl FnMut(&'a [u16]),
    ) -> Result<()> {
        let planes = [&self.keys, &self.values].into_iter().chain(&self.history);
        for (plane, range) in planes.zip(self.regions(position, undo)) {
            if !range.is_empty() {
                append(&plane.as_logical_slice::<u16>()?[range]);
            }
        }
        Ok(())
    }

    pub(in super::super) fn destinations<'a>(
        &'a mut self,
        position: usize,
        undo: bool,
        out: &mut Vec<&'a mut [u16]>,
    ) -> Result<()> {
        let regions = self.regions(position, undo);
        let planes = [&mut self.keys, &mut self.values]
            .into_iter()
            .chain(&mut self.history);
        for (plane, range) in planes.zip(regions) {
            if !range.is_empty() {
                out.push(&mut plane.as_logical_mut_slice::<u16>()?[range]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn rollback_bands_cover_exactly_the_live_rows_overwritten_once() {
    for rows in [4, 1024, 2048] {
        for at in [1, rows - 1, rows, rows + 2, 2 * rows - 1] {
            for span in [1, 2, rows - 1, rows, rows + 3, 2 * rows] {
                let mut covered = vec![0; rows * 2];
                for band in overwritten(rows, 2, at, at + span) {
                    for n in &mut covered[band] {
                        *n += 1;
                    }
                }
                let mut expected = vec![0; rows * 2];
                for step in at..at + span {
                    let row = step % rows;
                    if row < at {
                        expected[2 * row..2 * row + 2].fill(1);
                    }
                }
                assert_eq!(covered, expected, "rows={rows}, at={at}, span={span}");
            }
        }
    }
}
