//! Restore points inside a prompt. Reading already computes the encoder's
//! window rows of every token. Keep the rows before each multiple of
//! `SPACING`, so a prompt that changes near its end is not read again from
//! far back. The compressed rows are append-only and need no copy; a point
//! holds no decoder rows, so a full replay window must follow it.
use std::sync::Arc;

use super::super::{Cache, Progress, Snapshot};
use super::*;

pub(crate) const SPACING: usize = 2048;
// A ring starts at slot zero and no compressor pair is open at a point.
const _: () = assert!(SPACING % WINDOW == 0 && SPACING % 2 == 0);
/// All slots' points and the saved openings. Charged by model admission.
pub(crate) const BUDGET: usize = 1 << 30;
/// The same where [`BUDGET`] does not fit: about 20 points and no openings.
pub(crate) const FEW: usize = 56 << 20;
/// Clients start every conversation with the same system prompt and tools.
/// Points up to here are never dropped for newer ones. Four slots leave less
/// room for the points of each.
pub(crate) const fn opening(slots: usize) -> usize {
    if slots < 4 { 40_960 } else { 32_768 }
}
/// An upper bound for each token of an [`Opening`] with its points.
pub(crate) const OPENING_TOKEN_BYTES: usize = 4800;

#[derive(Clone)]
pub(crate) struct Point {
    pub(crate) position: usize,
    /// Every encoder layer's window, in layer order.
    pub(crate) windows: Arc<[u8]>,
}

/// GPU copies of the points inside the append that is running.
pub(crate) struct Capture {
    pub(crate) position: usize,
    pub(crate) windows: MlxBuffer,
}

/// The start of a conversation, which another slot can continue from any of
/// its points.
pub(crate) struct Opening {
    tokens: Vec<u32>,
    images: Vec<bool>,
    points: Vec<Point>,
    /// The append-only sections, in plan order.
    rows: Vec<Vec<u8>>,
}

impl Opening {
    pub(crate) fn point_depth(&self, input: &[u32]) -> usize {
        point_depth(&self.points, &self.tokens, input)
    }

    /// Whether both conversations have the same first point.
    pub(crate) fn same_start(&self, other: &Self) -> bool {
        self.tokens[..SPACING] == other.tokens[..SPACING]
    }
}

impl Cache {
    pub(crate) fn keep_points(&mut self, bytes: usize, opening: usize) {
        self.opening = opening;
        self.point_limit = bytes / self.plan().point_bytes().max(1);
    }

    pub(crate) fn prepare_points(
        &mut self,
        device: &MlxDevice,
        rows: usize,
        split: Option<usize>,
    ) {
        self.storage.captures.clear();
        let Some(split) = split.filter(|_| self.point_limit > 0) else {
            return;
        };
        let start = self.position();
        let first = (start + WINDOW).next_multiple_of(SPACING);
        for position in (first..=start + rows).step_by(SPACING) {
            // Without room for a copy the prompt is read all the same.
            let shape = vec![split, WINDOW, HEAD];
            let Ok(windows) = device.alloc_buffer(split * WINDOW_BYTES, DType::BF16, shape) else {
                break;
            };
            self.storage.captures.push(Capture { position, windows });
        }
        self.storage.capture_split = split;
    }

    /// Call after the append has completed on the GPU.
    pub(in super::super) fn publish_points(&mut self) {
        for capture in std::mem::take(&mut self.storage.captures) {
            // A point is optional. Never fail the prompt that produced it.
            let Ok(windows) = capture.windows.as_logical_slice::<u16>() else {
                continue;
            };
            self.points.push(Point {
                position: capture.position,
                windows: bytemuck::cast_slice(windows).into(),
            });
            if self.points.len() > self.point_limit {
                let oldest = self.points.partition_point(|p| p.position <= self.opening);
                self.points.remove(oldest.min(self.points.len() - 1));
            }
        }
    }

    pub(crate) fn points(&self) -> &[Point] {
        &self.points
    }

    /// The deepest point that `input` can continue from, or zero.
    pub(crate) fn point_depth(&self, input: &[u32]) -> usize {
        point_depth(&self.points, &self.tokens, input)
    }

    fn point(&self, position: usize) -> Result<Point> {
        self.points
            .iter()
            .find(|p| p.position == position)
            .cloned()
            .context("missing Flash-1017 restore point")
    }

    /// Go back to a point in this slot. Every later anchor must be gone.
    pub(crate) fn rewind(&mut self, position: usize) -> Result<Snapshot> {
        let point = self.point(position)?;
        let mut overwrite = Vec::new();
        self.plan().sections(position, false, |kind, size| {
            overwrite.extend_from_slice(point.section(kind));
            overwrite.resize(overwrite.len() + size - point.section(kind).len(), 0);
            Ok(())
        })?;
        let key = Arc::new(());
        self.anchors.retain(|anchor| anchor.strong_count() > 0);
        self.anchors.push(Arc::downgrade(&key));
        let anchor = Snapshot {
            key,
            overwrite,
            verify_rows: None,
            progress: Progress { decoder: 0, draft: 0 },
            position,
            cut: None,
        };
        self.restore(&anchor)?;
        Ok(anchor)
    }

    fn opening(&self, position: usize) -> Result<Opening> {
        let mut rows = Vec::new();
        self.storage.sections(position, true, |kind, data| {
            if kind.append_only() {
                rows.push(data.to_vec());
            }
            Ok(())
        })?;
        Ok(Opening {
            tokens: self.tokens[..position].to_vec(),
            images: self.images[..position].to_vec(),
            points: self.points.iter().filter(|p| p.position <= position).cloned().collect(),
            rows,
        })
    }

    /// How far this slot's restore points reach into its opening.
    pub(crate) fn opening_depth(&self) -> usize {
        self.points.iter().map(|p| p.position).filter(|&n| n <= self.opening).max().unwrap_or(0)
    }

    /// The deepest state of this slot that is still an opening.
    pub(crate) fn own_opening(&self) -> Result<Option<Opening>> {
        let depth = self.opening_depth();
        (depth > 0).then(|| self.opening(depth)).transpose()
    }

    /// Replace this slot by another one's state at a point. The other may be
    /// reading further.
    pub(crate) fn copy_point(&mut self, from: &Self, position: usize) -> Result<()> {
        self.install(
            from.tokens[..position].to_vec(),
            from.images[..position].to_vec(),
            from.points.iter().filter(|p| p.position <= position).cloned().collect(),
            |kind, dst| {
                dst.copy_from_slice(from.storage.section(kind, position)?);
                Ok(())
            },
        )
    }

    /// Replace this slot by the state at a point of `opening`.
    pub(crate) fn adopt(&mut self, opening: &Opening, position: usize) -> Result<()> {
        let mut rows = opening.rows.iter();
        let points = opening.points.iter().filter(|p| p.position <= position);
        self.install(
            opening.tokens[..position].to_vec(),
            opening.images[..position].to_vec(),
            points.cloned().collect(),
            |_, dst| {
                let src = rows.next().and_then(|rows| rows.get(..dst.len()));
                dst.copy_from_slice(src.context("opening changed shape")?);
                Ok(())
            },
        )
    }

    /// Replace this slot by the state at the last of `points`.
    pub(in super::super) fn install(
        &mut self,
        tokens: Vec<u32>,
        images: Vec<bool>,
        points: Vec<Point>,
        mut rows: impl FnMut(Section, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let point = points.last().context("missing Flash-1017 restore point")?;
        ensure!(point.position == tokens.len(), "foreign Flash-1017 restore point");
        self.poisoned = true;
        self.anchors.clear();
        self.points.clear();
        // A cancelled prompt may have left its own.
        self.storage.cut = None;
        self.storage.captures.clear();
        self.storage.sections_mut(tokens.len(), true, |kind, dst| {
            if kind.append_only() {
                return rows(kind, dst);
            }
            let saved = point.section(kind);
            dst[..saved.len()].copy_from_slice(saved);
            dst[saved.len()..].fill(0);
            Ok(())
        })?;
        self.tokens = tokens;
        self.images = images;
        self.restore_history()?;
        self.progress = Progress { decoder: 0, draft: 0 };
        self.points = points;
        self.poisoned = false;
        Ok(())
    }
}

fn point_depth(points: &[Point], tokens: &[u32], input: &[u32]) -> usize {
    let shared = tokens.iter().zip(input).take_while(|(a, b)| a == b).count();
    deepest(points.iter().map(|p| p.position), shared, input.len())
}

/// `shared` counts the leading tokens that both prompts have in common.
pub(crate) fn deepest(points: impl Iterator<Item = usize>, shared: usize, len: usize) -> usize {
    points.filter(|&n| n <= shared && cut::Cut::can_replay(n, len)).max().unwrap_or(0)
}

impl Plan {
    /// The size of one point: the windows before the last KV source layer.
    pub(crate) fn point_bytes(&self) -> usize {
        let last = self.groups.iter().rev().find(|g| g.compressor.is_some());
        last.map_or(0, |g| g.first * WINDOW_BYTES)
    }
}

impl Point {
    /// The stored rows of a section; empty for a decoder layer or a closed pair.
    fn section(&self, kind: Section) -> &[u8] {
        match kind {
            Section::Window(layer) => {
                self.windows.get(layer * WINDOW_BYTES..(layer + 1) * WINDOW_BYTES).unwrap_or(&[])
            }
            _ => &[],
        }
    }
}
