//! Image features for the rows of one window. The encoder loads with the
//! first image, and each image or video is encoded once per turn.
use super::request::Media;
use crate::{
    inference::{models::qwen4exp::forward, vision::qwen4::Tower},
    models::vit::qwen4::Projector,
};
use anyhow::{Context, Result};
use std::{collections::HashMap, ops::Range};

pub(super) struct Vision<'a> {
    projector: Option<&'a Projector>,
    tower: Option<Tower>,
}

/// The text rows of one image or video, as far as they are encoded.
#[derive(Default)]
struct Encoded {
    rows: Vec<f32>,
    pairs: usize,
}

/// Encoded sources of one turn, and the rows its current window needs.
#[derive(Default)]
pub(super) struct Features {
    sources: HashMap<usize, Encoded>,
    image: Vec<f32>,
    video: Vec<f32>,
}

impl Features {
    pub(super) fn window(&self) -> forward::Media<'_> {
        forward::Media {
            image: &self.image,
            video: &self.video,
        }
    }
}

impl<'a> Vision<'a> {
    pub(super) fn new(projector: Option<&'a Projector>) -> Self {
        Self {
            projector,
            tower: None,
        }
    }

    /// Collect what `window` needs. False when a picture is not ready yet: one
    /// call encodes one frame pair at most, so others can go on in between.
    pub(super) fn gather(
        &mut self,
        media: &Media,
        window: Range<usize>,
        features: &mut Features,
        stop: &dyn Fn() -> bool,
    ) -> Result<bool> {
        features.image.clear();
        features.video.clear();
        let ahead = |source: &usize, _: &mut _| {
            let mut spans = media.spans.iter();
            spans.any(|s| s.source == *source && s.pads.end > window.start)
        };
        features.sources.retain(ahead);
        for span in &media.spans {
            let pads = span.pads.start.max(window.start)..span.pads.end.min(window.end);
            if pads.is_empty() {
                continue;
            }
            let source = &media.sources[span.source];
            if self.tower.is_none() {
                let projector = self.projector.context("no Qwen4 projector")?;
                self.tower = Some(Tower::load(projector)?);
            }
            let tower = self.tower.as_mut().context("no Qwen4 image encoder")?;
            let width = tower.width();
            let first = span.rows.start + pads.start - span.pads.start;
            let rows = first * width..(first + pads.len()) * width;
            let encoded = features.sources.entry(span.source).or_default();
            if encoded.rows.len() < rows.end {
                if let Some(pixels) = source.pixels()? {
                    let pair = tower.pair(&pixels, encoded.pairs, stop)?;
                    if encoded.pairs == 0 {
                        encoded.rows.reserve_exact(pair.len() * pixels.grid().temporal);
                    }
                    encoded.rows.extend(pair);
                    encoded.pairs += 1;
                    if encoded.pairs == pixels.grid().temporal {
                        source.release();
                    }
                }
                return Ok(false);
            }
            let rows = &encoded.rows[rows];
            if source.video() {
                features.video.extend_from_slice(rows);
            } else {
                features.image.extend_from_slice(rows);
            }
        }
        Ok(true)
    }
}
