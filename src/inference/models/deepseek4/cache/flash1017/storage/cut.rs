//! A long served text edit can diverge just before both saved anchors.
//! Keep the encoder preimages of the last rows. Never move
//! the CED split, synthesize decoder history, or persist this delta.
use super::super::{Cache, Progress, Snapshot};
use super::*;
use std::sync::Arc;

// One row per earlier boundary covers an action header and a retokenized
// text edge.
pub(crate) const EXTRA: usize = super::super::prefix::HEADER_TAIL;
/// The shortest append that leaves a complete cut behind.
pub(crate) const MIN_ROWS: usize = WINDOW + EXTRA;
const PAIRS: usize = EXTRA + 1;

pub(crate) struct Cut {
    pub(crate) end: usize,
    pub(crate) windows: MlxBuffer,
    pools: Vec<(usize, [MlxBuffer; 2])>,
    pub(super) split: usize,
}

// At most one suspended rollback plus the new, still-unpublished delta.
// Charging every backbone layer also bounds any supported CED split.
pub(crate) fn scratch_per_slot(windows: u64, pools: u64) -> u64 {
    2 * ((windows / WINDOW as u64) * EXTRA as u64 + (pools / 2) * PAIRS as u64)
}

impl Cut {
    pub(crate) fn pools(&self, layer: usize) -> Option<&[MlxBuffer; 2]> {
        self.pools.iter().find(|p| p.0 == layer).map(|p| &p.1)
    }

    pub(crate) fn can_replay(position: usize, len: usize) -> bool {
        // The last ID is reserved for the one-row logit forward.
        len.saturating_sub(position) > WINDOW
    }

    /// The state before the prompt's last token, from the state after it.
    /// The token overwrote one row of every ring. That row lies outside the
    /// window of whatever takes the token's place, and is overwritten by it.
    fn step_back(self, key: Arc<()>, prompt: &Snapshot, plan: &Plan) -> Result<Snapshot> {
        ensure!(prompt.position == self.end && prompt.verify_rows.is_none(), "foreign Flash-1017 cut");
        let position = self.end - 1;
        let mut anchor = Snapshot {
            key,
            overwrite: prompt.overwrite.clone(),
            verify_rows: None,
            progress: Progress {
                decoder: prompt.progress.decoder.min(position),
                draft: prompt.progress.draft.min(position),
            },
            position,
            cut: None,
        };
        let mut offset = 0;
        plan.sections(position, false, |section, size| {
            let dst = &mut anchor.overwrite[offset..offset + size];
            offset += size;
            self.restore_pair(section, position, dst)
        })?;
        anchor.cut = Some(self);
        Ok(anchor)
    }

    /// The open compressor pair as it was at `pos`.
    fn restore_pair(&self, section: Section, pos: usize, dst: &mut [u8]) -> Result<()> {
        let (layer, which) = match section {
            Section::PendingKv(layer) => (layer, 0),
            Section::PendingScore(layer) => (layer, 1),
            _ => return Ok(()),
        };
        let pair = self.pools(layer).context("missing Flash-1017 cut pair")?;
        let src: &[u8] = bytemuck::cast_slice(pair[which].as_logical_slice::<f32>()?);
        let stride = POOL_BYTES / 2;
        for i in 0..2 {
            let slot = (pos + i) % 2 * stride;
            // Saved rows are [end - EXTRA - 2, end - 1).
            let from = (EXTRA + pos + i - self.end) * stride;
            dst[slot..slot + stride].copy_from_slice(&src[from..from + stride]);
        }
        Ok(())
    }

    // Consume the descendant rather than keeping two branches over one
    // append-only slab. Before this dispatch no snapshot existed between
    // the cut and its parent, so restoring the parent revokes all successors.
    pub(in super::super) fn rewind(
        self,
        anchor: &mut Snapshot,
        plan: &Plan,
        pos: usize,
    ) -> Result<()> {
        ensure!(
            anchor.position == self.end || anchor.position + 1 == self.end,
            "foreign Flash-1017 cut"
        );
        let retained = self.end - pos;
        ensure!((1..=EXTRA).contains(&retained), "invalid Flash-1017 cut");
        let windows: &[u8] = bytemuck::cast_slice(self.windows.as_logical_slice::<u16>()?);
        let mut offset = 0;
        plan.sections(pos, false, |section, size| {
            let dst = &mut anchor.overwrite[offset..offset + size];
            offset += size;
            match section {
                Section::Window(layer) if layer < self.split => {
                    for i in 0..retained {
                        let src = ((layer + 1) * EXTRA - retained + i) * ROW_BYTES;
                        let slot = (pos + i) % WINDOW * ROW_BYTES;
                        dst[slot..slot + ROW_BYTES].copy_from_slice(&windows[src..src + ROW_BYTES]);
                    }
                }
                Section::PendingKv(_) | Section::PendingScore(_) => {
                    self.restore_pair(section, pos, dst)?;
                }
                // A Replay never produced the earlier decoder rows. Mark
                // both local cursors stale; only a complete replay can draw.
                Section::Window(_) | Section::DraftWindow(_) => dst.fill(0),
                Section::Compressed(_) | Section::Index(_) => unreachable!(),
            }
            Ok(())
        })?;
        anchor.position = pos;
        anchor.progress = Progress {
            decoder: 0,
            draft: 0,
        };
        Ok(())
    }
}

impl Cache {
    /// Snapshots after a prompt that was read in one piece: the prompt's end,
    /// and the boundary before its last token if the append left a cut.
    pub(crate) fn snapshot_pair(&mut self) -> Result<(Snapshot, Option<Snapshot>)> {
        let cut = self.storage.cut.take().filter(|cut| cut.end == self.position());
        let prompt = self.snapshot()?;
        let Some(cut) = cut else { return Ok((prompt, None)) };
        // Restoring the earlier boundary must revoke the later one.
        let key = Arc::new(());
        self.anchors.insert(self.anchors.len() - 1, Arc::downgrade(&key));
        let before = cut.step_back(key, &prompt, self.plan())?;
        Ok((prompt, Some(before)))
    }

    pub(crate) fn prepare_cut(
        &mut self,
        device: &MlxDevice,
        rows: usize,
        split: Option<usize>,
    ) -> Result<()> {
        self.storage.cut = None;
        // Either Replay or Last can reach the recovery boundary. Both
        // produce the encoder rows needed to rewind a retokenized header.
        let Some(split) = split.filter(|_| rows >= MIN_ROWS) else {
            return Ok(());
        };
        let mut pools = Vec::new();
        for group in &self.storage.plan.groups {
            if group.pools.is_some() {
                ensure!(
                    group.first < split,
                    "gated producer beyond Flash-1017 encoder"
                );
                let pair = || device.alloc_buffer(PAIRS * HEAD * 4, DType::F32, vec![PAIRS, HEAD]);
                pools.push((group.first, [pair()?, pair()?]));
            }
        }
        self.storage.cut = Some(Cut {
            end: self.position() + rows,
            windows: device.alloc_buffer(
                EXTRA * split * ROW_BYTES,
                DType::BF16,
                vec![split, EXTRA, HEAD],
            )?,
            pools,
            split,
        });
        Ok(())
    }
}
