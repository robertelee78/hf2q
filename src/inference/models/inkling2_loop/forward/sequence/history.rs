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
    pub(in super::super) fn overwritten(&self, at: usize, until: usize) -> [[Range<usize>; 2]; 6] {
        let k = self.shape.kv * self.shape.dim;
        let kv = overwritten(self.capacity(), k, at, until);
        let input = overwritten(4, k, at, until);
        let output = overwritten(4, self.shape.width, at, until);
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
        let k = self.shape.kv * self.shape.dim;
        let kv = region(self.capacity(), k, position, undo);
        let input = region(4, k, position, undo);
        let output = region(4, self.shape.width, position, undo);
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

#[cfg(test)]
impl Slot {
    // Directly initialize a deterministic physical prefix, not the result of
    // running a long prompt. Each visit/stream and ring edge is distinguishable.
    pub(in super::super) fn seed_boundary(&mut self, position: usize) -> Result<()> {
        let slot = self.owner.cache_slot as usize;
        let regions = self.regions(position, false);
        let planes = [&mut self.keys, &mut self.values]
            .into_iter()
            .chain(&mut self.history);
        for (i, (plane, range)) in planes.zip(regions).enumerate() {
            let width = plane.element_count() / plane.shape()[1];
            for (j, row) in plane.as_logical_mut_slice::<bf16>()?[range]
                .chunks_exact_mut(width)
                .enumerate()
            {
                let x = ((slot * 31 + i * 7 + j) % 251) as f32 - 125.;
                row.fill(bf16::from_f32(x / 2048.));
            }
        }
        self.settle(position);
        Ok(())
    }

    pub(in super::super) fn verify_write(&self, w: &Weights, ops: &mut Ops<'_>) -> Result<usize> {
        let pos = self.cursor - 1;
        for (dst, src) in [(&self.keys, &self.row.key), (&self.values, &self.row.value)] {
            let row = src.as_logical_slice::<u16>()?;
            let offset = pos % self.capacity() * row.len();
            assert_eq!(
                &dst.as_logical_slice::<u16>()?[offset..offset + row.len()],
                row
            );
        }
        for (dst, src) in self.history.iter().zip(&self.row.raw) {
            let row = src.as_logical_slice::<f32>()?;
            let offset = pos % 4 * row.len();
            let written = &dst.as_logical_slice::<bf16>()?[offset..offset + row.len()];
            assert!(written
                .iter()
                .zip(row)
                .all(|(a, &b)| a.to_bits() == bf16::from_f32(b).to_bits()));
        }
        if !self.owner.global {
            return Ok(0);
        }
        // Repeat just the clip at position zero, so the log-factor check
        // uses the same rounded producer without assuming a SIMD sum tree.
        let query = alloc(ops.device, DType::BF16, self.row.query.shape())?;
        let rel = alloc(ops.device, DType::BF16, self.row.relative.shape())?;
        let batch = state::Batch::new(self.mode, 1, &[state::Lane { start: 0, valid: 1 }])?;
        let mut e = ops.device.command_encoder()?;
        batch.dispatch_queries(
            &mut e,
            &mut ops.registry.borrow_mut(),
            ops.device,
            &self.row.q,
            &self.row.rel,
            w.get("attn_q_clip.scale")?,
            w.get("attn_rel_clip.scale")?,
            &query,
            &rel,
        )?;
        e.commit_and_wait()?;
        let scale = 1.0 + 0.1 * (self.cursor as f32 / 8192.).max(1.).ln();
        let mut changed = 0;
        for (dst, src) in [(&self.row.query, &query), (&self.row.relative, &rel)] {
            for (&a, &b) in dst
                .as_logical_slice::<bf16>()?
                .iter()
                .zip(src.as_logical_slice::<bf16>()?)
            {
                assert_eq!(a.to_bits(), bf16::from_f32(b.to_f32() * scale).to_bits());
                changed += usize::from(a != b);
            }
        }
        Ok(changed)
    }
}
