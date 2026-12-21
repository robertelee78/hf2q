//! Project once per uncached source, then lend just the rows addressed by
//! each physical window. Neither RGB nor projections enter a cache record.
use super::media::Media;
use crate::{
    core::qwen4_encoding::Span,
    inference::{models::qwen4exp::forward, vision::qwen4::Tower},
};
use anyhow::{ensure, Context, Result};
use std::ops::Range;

// A timestamp and vision controls separate consecutive temporal segments.
// The graph consumes a dense stream per modality, not per source or segment.
struct Segment {
    pads: Range<usize>,
    first: usize,
}

#[derive(Default)]
struct Rows {
    segments: Vec<Segment>,
    data: Vec<f32>,
}

impl Rows {
    fn offset(&self, cursor: usize) -> usize {
        let i = self.segments.partition_point(|s| s.pads.end <= cursor);
        self.segments.get(i).map_or(self.data.len(), |s| {
            s.first + cursor.saturating_sub(s.pads.start) * WIDTH
        })
    }

    fn window(&self, start: usize, end: usize) -> &[f32] {
        &self.data[self.offset(start)..self.offset(end)]
    }
}

const WIDTH: usize = 2048;

#[derive(Default)]
pub(in crate::serve::api::qwen4) struct Projected {
    images: Rows,
    videos: Rows,
}

impl Projected {
    pub(in crate::serve::api::qwen4) fn window(
        &self,
        start: usize,
        count: usize,
    ) -> forward::Media<'_> {
        forward::Media {
            image: self.images.window(start, start + count),
            video: self.videos.window(start, start + count),
        }
    }

    fn layout(spans: &[Span], is_video: impl Fn(usize) -> bool) -> Self {
        let mut result = Self::default();
        let mut sizes = [0; 2];
        for span in spans {
            let video = is_video(span.source);
            let rows = if video {
                &mut result.videos
            } else {
                &mut result.images
            };
            let size = &mut sizes[usize::from(video)];
            rows.segments.push(Segment {
                pads: span.pads.clone(),
                first: *size,
            });
            *size += span.rows.len() * WIDTH;
        }
        result.images.data.reserve_exact(sizes[0]);
        result.videos.data.reserve_exact(sizes[1]);
        result
    }
}

impl Media {
    pub(in crate::serve::api::qwen4) fn project(
        &self,
        tower: Option<&mut Tower>,
        cached: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Projected> {
        let i = self.spans.partition_point(|s| s.pads.end <= cached);
        let Some(next) = self.spans.get(i) else {
            return Ok(Projected::default());
        };
        // A rewind can bisect any image or temporal segment. V1 computes an
        // entire source; include its earlier spans so offsets remain absolute.
        let first = next.source;
        let spans = &self.spans[self.spans.partition_point(|s| s.source < first)..];
        let tower = tower.context("missing admitted Qwen4 vision tower")?;
        let mut projected = Projected::layout(spans, |i| self.sources[i].clock.is_some());
        for src in &self.sources[first..] {
            let dst = if src.clock.is_some() {
                &mut projected.videos
            } else {
                &mut projected.images
            };
            let start = dst.data.len();
            tower.append(&src.pixels, &mut dst.data, cancelled)?;
            ensure!(
                dst.data.len() - start == src.pixels.tokens() * WIDTH,
                "wrong Qwen4 projection shape"
            );
        }
        Ok(projected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewind_inside_a_later_pair_keeps_offsets_across_text_and_other_sources() {
        // Numbers stand for distinct BF16-exact projected vectors. Physical
        // offsets include intervening controls, stamps and ordinary tokens.
        let mut spans = Vec::new();
        for (source, start, rows) in [
            (0, 4, 0..2),
            (1, 9, 0..4),
            (1, 18, 4..8),
            (2, 26, 0..2),
            (3, 31, 0..2),
        ] {
            spans.push(Span::after(&spans, source, rows, start, 2));
        }
        let mut p = Projected::layout(&spans[1..], |i| i == 1 || i == 3);
        for id in [10., 11., 12., 13., 14., 15., 16., 17., 30., 31.] {
            p.videos.data.extend(std::iter::repeat_n(id, WIDTH));
        }
        for id in [20., 21.] {
            p.images.data.extend(std::iter::repeat_n(id, WIDTH));
        }
        let check = |start, count, images: &[f32], videos: &[f32]| {
            let m = p.window(start, count);
            for (got, expected) in [(m.image, images), (m.video, videos)] {
                assert_eq!(got.len(), expected.len() * WIDTH);
                for (row, value) in got.chunks_exact(WIDTH).zip(expected) {
                    assert!(row.iter().all(|x| x == value));
                }
            }
        };
        check(12, 7, &[], &[13., 14.]);
        check(13, 5, &[], &[]);
        check(20, 12, &[20., 21.], &[16., 17., 30.]);
        check(27, 6, &[21.], &[30., 31.]);
        check(33, 1, &[], &[]);
    }
}
