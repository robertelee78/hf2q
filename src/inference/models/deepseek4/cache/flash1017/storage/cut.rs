//! A long served text edit can diverge just before both saved anchors.
//! Keep the encoder preimages immediately before P-1. Never move
//! the CED split, synthesize decoder history, or persist this delta.
use super::super::{Cache, Progress, Snapshot};
use super::*;

// Recovery already holds the final prefill row. One additional row per
// earlier boundary covers an action header and a retokenized text edge.
pub(crate) const EXTRA: usize = super::super::prefix::HEADER_TAIL - 1;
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

    // Consume the descendant rather than keeping two branches over one
    // append-only slab. Before this dispatch no snapshot existed between
    // the cut and its parent, so restoring the parent revokes all successors.
    pub(in super::super) fn rewind(
        self,
        anchor: &mut Snapshot,
        plan: &Plan,
        pos: usize,
    ) -> Result<()> {
        ensure!(anchor.position == self.end, "foreign Flash-1017 cut");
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
                Section::PendingKv(layer) | Section::PendingScore(layer) => {
                    let which = usize::from(matches!(section, Section::PendingScore(_)));
                    let pair = self.pools(layer).context("missing Flash-1017 cut pair")?;
                    let src: &[u8] = bytemuck::cast_slice(pair[which].as_logical_slice::<f32>()?);
                    let stride = POOL_BYTES / 2;
                    for i in 0..2 {
                        let slot = (pos + i) % 2 * stride;
                        // Saved rows are [end - EXTRA - 2, end - 1).
                        let from = (EXTRA - retained + i) * stride;
                        dst[slot..slot + stride].copy_from_slice(&src[from..from + stride]);
                    }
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
    pub(crate) fn prepare_cut(
        &mut self,
        device: &MlxDevice,
        rows: usize,
        split: Option<usize>,
    ) -> Result<()> {
        self.storage.cut = None;
        // Either Replay or Last can reach the recovery boundary. Both
        // produce the encoder rows needed to rewind a retokenized header.
        let Some(split) = split.filter(|_| rows >= WINDOW + EXTRA) else {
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
