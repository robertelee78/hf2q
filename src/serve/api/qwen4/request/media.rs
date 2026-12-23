//! Inspect headers and timing without pixels. Only decode once the entire
//! rendered context, output limits and reserved staging fit. Keep sources in
//! E1 order, including stably reordered tool results.
use super::{
    invalid,
    wire::{refused, Part},
    ApiError,
};
use crate::{
    core::qwen4_encoding::{Layout, Span},
    inference::vision::qwen4::{
        video::{self, Refusal},
        FrameIdentity, Grid, ImagePlan, Prepared,
    },
};
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, sync::Mutex};

pub(crate) struct Source {
    pub digest: [u8; 32],
    pub clock: Option<(u32, u32)>,
    pub grid: Grid,
    pixels: Pixels,
}

/// An image waits as its few encoded bytes. It is decoded when its rows are
/// next, one at a time, and not at all when the prefix is already cached.
enum Pixels {
    Encoded(ImagePlan<Vec<u8>>),
    Decoded(Prepared),
}

impl Source {
    pub fn tokens(&self) -> usize {
        self.grid.temporal * self.grid.height * self.grid.width / 4
    }

    /// Lend the pixels to `encode`, and drop them after it.
    pub fn with_pixels<T>(
        &self,
        encode: impl FnOnce(&Prepared) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        match &self.pixels {
            Pixels::Encoded(plan) => encode(&plan.prepare(|| Ok(()))?),
            Pixels::Decoded(pixels) => encode(pixels),
        }
    }

    fn frames(&self) -> &[FrameIdentity] {
        match &self.pixels {
            Pixels::Encoded(_) => &[], // the digest covers the whole image
            Pixels::Decoded(pixels) => pixels.frames(),
        }
    }
}
#[derive(Default)]
pub(crate) struct Media {
    pub sources: Vec<Source>,
    pub spans: Vec<Span>,
}

impl Media {
    /// A cache plan may outlive the decoder and the projector. Bind all media,
    /// not just grids or placeholder IDs. Exclude trailing chat text so that a
    /// matching visual conversation can still reuse its processed prefix.
    pub(crate) fn identity(
        &self,
        projector: [u8; 32],
    ) -> anyhow::Result<Option<crate::inference::models::qwen4exp::cache::Media>> {
        if self.sources.is_empty() {
            return Ok(None);
        }
        let mut content = Sha256::new();
        content.update(
            b"hf2q.qwen4.inline-image.v1/avfoundation-bgra-rgb8/hf2q.qwen4.video.v1/paired-bf16\0",
        );
        #[cfg(target_os = "macos")]
        {
            use sysctl::Sysctl;
            let build = sysctl::Ctl::new("kern.osversion")?.value_string()?;
            anyhow::ensure!(!build.is_empty(), "missing Apple decoder build");
            content.update(build.as_bytes());
        }
        let mut grids = Sha256::new();
        let mut frames = Sha256::new();
        for src in &self.sources {
            content.update(src.digest);
            let (s, d) = src.clock.unwrap_or((0, 0));
            frames.update(s.to_le_bytes());
            frames.update(d.to_le_bytes());
            let grid = src.grid;
            for v in [grid.temporal, grid.height, grid.width] {
                grids.update((v as u64).to_le_bytes());
            }
            for frame in src.frames() {
                frames.update((frame.index as u64).to_le_bytes());
                frames.update(frame.decoded_sha256.as_bytes());
                frames.update(frame.resized_sha256.as_bytes());
            }
        }
        // Each temporal segment has a fresh base after its timestamp. Bind
        // physical placement as well as row order and the exact spatial axes.
        for span in &self.spans {
            for n in [
                span.source,
                span.rows.start,
                span.rows.end,
                span.pads.start,
                span.pads.end,
                span.width,
            ] {
                grids.update((n as u64).to_le_bytes());
            }
        }
        Ok(Some(crate::inference::models::qwen4exp::cache::Media {
            content: content.finalize().into(),
            grids: grids.finalize().into(),
            frames: frames.finalize().into(),
            projector,
        }))
    }
}

pub(super) struct Admission<'a> {
    pub staging_bytes: usize,
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    /// Video needs a decoder qualification of its own.
    pub video: bool,
}

enum Input {
    Image(ImagePlan<Vec<u8>>, [u8; 32]),
    Video(video::Clip),
}
impl Input {
    fn grid(&self) -> Grid {
        match self {
            Self::Image(plan, _) => plan.grid,
            Self::Video(clip) => clip.plan.grid(),
        }
    }
    fn layout(&self) -> Layout<'_> {
        let grid = self.grid();
        Layout {
            width: grid.width / 2,
            height: grid.height / 2,
            timestamps: match self {
                Self::Image(..) => &[],
                Self::Video(clip) => clip.plan.timestamps(),
            },
        }
    }
}

fn image(part: &Part<'_>) -> Result<Input, ApiError> {
    let bad = || invalid(&part.param, "invalid inline Qwen4 PNG or JPEG");
    let (prefix, encoded) = part.data.split_once(',').ok_or_else(bad)?;
    let (format, trailer): (image::ImageFormat, &[u8]) = match prefix {
        "data:image/png;base64" => (image::ImageFormat::Png, b"\0\0\0\0IEND\xaeB\x60\x82"),
        "data:image/jpeg;base64" | "data:image/jpg;base64" => {
            (image::ImageFormat::Jpeg, b"\xff\xd9")
        }
        _ => {
            return Err(ApiError::unsupported_input(
                &part.param,
                "only inline PNG or JPEG data URIs are supported",
            ))
        }
    };
    let bytes = STANDARD.decode(encoded).map_err(|_| bad())?;
    if !bytes.ends_with(trailer) || image::guess_format(&bytes).ok() != Some(format) {
        return Err(bad());
    }
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let plan = ImagePlan::new(bytes).map_err(|_| bad())?;
    // The status line cannot wait for the worker, so a damaged image is found
    // here: decoded and dropped, one at a time, and once however often the
    // conversation sends it again.
    static INTACT: Mutex<BTreeSet<[u8; 32]>> = Mutex::new(BTreeSet::new());
    let mut intact = INTACT.lock().map_err(|_| ApiError::internal_error())?;
    if !intact.contains(&digest) {
        plan.check().map_err(|_| bad())?;
        if intact.len() == 1 << 16 {
            intact.clear();
        }
        intact.insert(digest);
    }
    Ok(Input::Image(plan, digest))
}

pub(super) struct Plans<'a> {
    inputs: Vec<Option<(&'a str, Input)>>,
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

impl<'a> Plans<'a> {
    pub fn inspect(
        body: usize,
        parts: &'a [Part<'_>],
        admission: Option<&Admission<'a>>,
    ) -> Result<Self, ApiError> {
        if parts.is_empty() {
            return Ok(Self {
                inputs: Vec::new(),
                cancelled: &|| false,
            });
        }
        let videos: Vec<_> = parts.iter().filter(|p| p.video).collect();
        let mut data = video::Inputs::default();
        for p in &videos {
            data.push(&p.data).map_err(|e| refused(&p.param, e))?;
        }
        let Some(Admission {
            staging_bytes,
            cancelled,
            ..
        }) = admission.filter(|a| a.video || videos.is_empty())
        else {
            return Err(if let Some(v) = videos.first() {
                refused(&v.param, Refusal::Unsupported)
            } else {
                ApiError::no_mmproj_loaded()
            });
        };

        let batch = video::inspect(body, data, *cancelled)
            .map_err(|(i, e)| refused(&videos[i].param, e))?;
        if batch.bytes > *staging_bytes {
            return Err(refused(&videos[0].param, Refusal::Capacity));
        }
        let mut clips = batch.clips.into_iter();
        let mut inputs = Vec::with_capacity(parts.len());
        for part in parts {
            if cancelled() {
                return Err(ApiError::internal_error());
            }
            let input = if part.video {
                Input::Video(clips.next().expect("one plan per accepted clip"))
            } else {
                image(part)?
            };
            inputs.push(Some((part.param.as_str(), input)));
        }
        Ok(Self {
            inputs,
            cancelled: *cancelled,
        })
    }
    pub fn layouts(&self) -> Vec<Layout<'_>> {
        self.inputs
            .iter()
            .flatten()
            .map(|(_, p)| p.layout())
            .collect()
    }
    pub fn decode(mut self, mut spans: Vec<Span>) -> Result<Media, ApiError> {
        let mut sources = Vec::with_capacity(self.inputs.len());
        for span in &mut spans {
            if span.rows.start == 0 {
                let (param, input) = self.inputs[span.source]
                    .take()
                    .ok_or_else(ApiError::internal_error)?;
                let grid = input.grid();
                let source = match input {
                    Input::Image(plan, digest) => Source {
                        digest,
                        clock: None,
                        grid,
                        pixels: Pixels::Encoded(plan),
                    },
                    Input::Video(clip) => Source {
                        digest: clip.digest,
                        clock: Some(clip.clock()),
                        grid,
                        pixels: Pixels::Decoded(
                            clip.decode(self.cancelled).map_err(|e| refused(param, e))?,
                        ),
                    },
                };
                sources.push(source);
            }
            span.source = sources.len() - 1;
        }
        if sources.len() != self.inputs.len() {
            return Err(ApiError::internal_error());
        }
        Ok(Media { sources, spans })
    }
}
