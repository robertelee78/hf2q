//! Expand at the exact E1 emission point. In particular, tool results have
//! already been sorted by their originating calls when we attach the rows.
use super::{field, Json, Prompt, IMAGE, VIDEO, VISION_END, VISION_START};
use anyhow::{Context, Result};
use std::ops::Range;

#[derive(Clone, Copy)]
pub(crate) struct Layout<'a> {
    /// Spatial dimensions after the 2x2 merge.
    pub height: usize,
    pub width: usize,
    /// One entry per video temporal pair. Empty for a still image.
    pub timestamps: &'a [String],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub source: usize,
    pub rows: Range<usize>,
    pub pads: Range<usize>,
    pub width: usize,
    base: usize,
}

impl Span {
    /// Only the immediately preceding temporal segment sets the new base.
    pub(crate) fn after(
        previous: &[Self],
        source: usize,
        rows: Range<usize>,
        start: usize,
        width: usize,
    ) -> Self {
        let base = previous
            .last()
            .map_or(start, |p| p.next() + (start - p.pads.end));
        Self {
            source,
            pads: start..start + rows.len(),
            rows,
            width,
            base,
        }
    }

    fn next(&self) -> usize {
        self.base + self.width.max(self.pads.len() / self.width)
    }

    /// Spans are ordered by physical offset, not by the original message index.
    /// Text after the final span keeps the same delta throughout decode.
    pub(crate) fn rope(spans: &[Self], offset: usize) -> [u32; 3] {
        let Some(span) = spans[..spans.partition_point(|s| s.pads.start <= offset)].last() else {
            return [offset as u32; 3];
        };
        if offset >= span.pads.end {
            return [(span.next() + (offset - span.pads.end)) as u32; 3];
        }
        let i = offset - span.pads.start;
        [
            span.base as u32,
            (span.base + i / span.width) as u32,
            (span.base + i % span.width) as u32,
        ]
    }
}

impl Prompt<'_> {
    pub(super) fn expand(&mut self, part: &Json) -> Result<()> {
        // The public adapter replaces *every* media object with a local ordinal,
        // never a URL supplied by the caller. Ordinary strings cannot reach here.
        let source = field(field(part, "image_url"), "url")
            .text()
            .context("missing Qwen4 media ordinal")?
            .parse::<usize>()?;
        let layout = *self
            .layouts
            .get(source)
            .context("unbound Qwen4 media ordinal")?;
        let n = layout.height * layout.width;
        let video = !layout.timestamps.is_empty();
        self.ids.push(VISION_START);
        for pair in 0..layout.timestamps.len().max(1) {
            if video {
                self.data(&layout.timestamps[pair])?;
                self.ids.push(VISION_START);
            }
            let start = self.ids.len();
            self.ids
                .resize(start + n, if video { VIDEO } else { IMAGE });
            self.spans.push(Span::after(
                &self.spans,
                source,
                pair * n..(pair + 1) * n,
                start,
                layout.width,
            ));
            if video {
                self.ids.push(VISION_END);
            }
        }
        self.ids.push(VISION_END);
        Ok(())
    }
}
