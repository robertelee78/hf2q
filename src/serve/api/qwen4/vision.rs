//! Image features for the rows of one window. The encoder loads with the
//! first image, and each image or video is encoded once per turn.
use super::request::Media;
use crate::{
    inference::{
        models::qwen4exp::forward,
        vision::qwen4::Tower,
    },
    models::vit::qwen4::Projector,
};
use anyhow::{Context, Result};
use std::{collections::HashMap, ops::Range};

pub(super) struct Vision<'a> {
    projector: Option<&'a Projector>,
    tower: Option<Tower>,
}

/// Encoded sources of one turn, and the rows its current window needs.
#[derive(Default)]
pub(super) struct Features {
    sources: HashMap<usize, Vec<f32>>,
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

    pub(super) fn gather(
        &mut self,
        media: &Media,
        window: Range<usize>,
        features: &mut Features,
    ) -> Result<()> {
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
            if !features.sources.contains_key(&span.source) {
                if self.tower.is_none() {
                    let projector = self.projector.context("no Qwen4 projector")?;
                    self.tower = Some(Tower::load(projector)?);
                }
                let tower = self.tower.as_mut().context("no Qwen4 image encoder")?;
                features.sources.insert(span.source, tower.forward(&source.pixels()?)?);
            }
            let encoded = &features.sources[&span.source];
            let count = media.spans.iter().filter(|s| s.source == span.source);
            let width = encoded.len() / count.map(|s| s.pads.len()).sum::<usize>();
            let first = span.rows.start + pads.start - span.pads.start;
            let rows = encoded
                .get(first * width..(first + pads.len()) * width)
                .context("Qwen4 image features do not match the prompt")?;
            if source.video() {
                features.video.extend_from_slice(rows);
            } else {
                features.image.extend_from_slice(rows);
            }
        }
        Ok(())
    }
}
