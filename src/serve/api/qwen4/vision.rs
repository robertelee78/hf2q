//! Image features for the rows of one window. The encoder loads with the
//! first image, and each image is encoded once per turn.
use super::request::Media;
use crate::{
    inference::{
        models::qwen4exp::forward,
        vision::qwen4::{Arithmetic, Tower},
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
        // Prompt rows only move forward. Keep no image that is behind them.
        features.sources.retain(|&source, _| {
            let mut spans = media.spans.iter().filter(|s| s.source == source);
            spans.any(|s| s.pads.end > window.start)
        });
        for span in &media.spans {
            let pads = span.pads.start.max(window.start)..span.pads.end.min(window.end);
            if pads.is_empty() {
                continue;
            }
            let source = &media.sources[span.source];
            if !features.sources.contains_key(&span.source) {
                if self.tower.is_none() {
                    let projector = self.projector.context("no Qwen4 projector")?;
                    self.tower = Some(Tower::load(projector, Arithmetic::Bf16)?);
                }
                let tower = self.tower.as_mut().context("no Qwen4 image encoder")?;
                features
                    .sources
                    .insert(span.source, source.with_pixels(|p| tower.forward(p))?);
            }
            let encoded = &features.sources[&span.source];
            let width = encoded.len() / source.tokens();
            let first = span.rows.start + pads.start - span.pads.start;
            let rows = encoded
                .get(first * width..(first + pads.len()) * width)
                .context("Qwen4 image features do not match the prompt")?;
            if source.clock.is_some() {
                features.video.extend_from_slice(rows);
            } else {
                features.image.extend_from_slice(rows);
            }
        }
        Ok(())
    }
}
