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
        Grid, ImagePlan, Prepared,
    },
};
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};

pub(crate) struct Source {
    pub digest: [u8; 32],
    pub clock: Option<(u32, u32)>,
    pub pixels: Prepared,
}
#[derive(Default)]
pub(crate) struct Media {
    pub sources: Vec<Source>,
    pub spans: Vec<Span>,
    // Drop pixels before releasing their slot and ledger pin.
    _lease: Option<super::super::worker::Lease>,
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
            let grid = src.pixels.grid();
            for v in [grid.temporal, grid.height, grid.width] {
                grids.update((v as u64).to_le_bytes());
            }
            for frame in src.pixels.frames() {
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

pub(in crate::serve::api::qwen4) struct Admission<'a> {
    pub staging_bytes: usize,
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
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
    let digest = Sha256::digest(&bytes).into();
    let plan = ImagePlan::new(bytes).map_err(|_| bad())?;
    Ok(Input::Image(plan, digest))
}

pub(super) struct Plans {
    inputs: Vec<Option<(String, Input)>>,
}

impl Plans {
    pub fn inspect(
        body: usize,
        parts: Vec<Part<'_>>,
        admission: Option<&Admission<'_>>,
    ) -> Result<Self, ApiError> {
        if parts.is_empty() {
            return Ok(Self { inputs: Vec::new() });
        }
        let videos: Vec<_> = parts.iter().filter(|p| p.video).collect();
        let mut data = video::Inputs::default();
        for p in &videos {
            data.push(&p.data).map_err(|e| refused(&p.param, e))?;
        }
        let Some(Admission {
            staging_bytes,
            cancelled,
            video,
        }) = admission
        else {
            return Err(if let Some(v) = videos.first() {
                refused(&v.param, Refusal::Unsupported)
            } else {
                ApiError::no_mmproj_loaded()
            });
        };

        if !*video {
            if let Some(v) = videos.first() {
                return Err(refused(&v.param, Refusal::Unsupported));
            }
        }
        let batch = video::inspect(body, data, *cancelled)
            .map_err(|(i, e)| refused(&videos[i].param, e))?;
        if batch.bytes > *staging_bytes {
            return Err(refused(&videos[0].param, Refusal::Capacity));
        }
        let mut remaining = staging_bytes - batch.bytes;
        let mut clips = batch.clips.into_iter();
        let mut inputs = Vec::with_capacity(parts.len());
        for part in parts {
            if cancelled() {
                return Err(ApiError::internal_error());
            }
            let input = if part.video {
                Input::Video(clips.next().expect("one plan per accepted clip"))
            } else {
                let input = image(&part)?;
                let g = input.grid();
                // Two temporal F32 stem slices, one resized RGB copy and F32 projections.
                // Source decoding and resize scratch are separate L2 reservations.
                let resized = g.width * g.height * 16 * 16;
                remaining = remaining
                    .checked_sub(27 * resized + 8192 * (resized / 1024))
                    .ok_or_else(ApiError::queue_full)?;
                input
            };
            inputs.push(Some((part.param, input)));
        }
        Ok(Self { inputs })
    }
    pub fn layouts(&self) -> Vec<Layout<'_>> {
        self.inputs
            .iter()
            .flatten()
            .map(|(_, p)| p.layout())
            .collect()
    }
    pub fn decode(
        mut self,
        mut spans: Vec<Span>,
        cancelled: &(dyn Fn() -> bool + Sync),
        lease: Option<super::super::worker::Lease>,
    ) -> Result<Media, ApiError> {
        let mut sources = Vec::with_capacity(self.inputs.len());
        for span in &mut spans {
            if span.rows.start == 0 {
                let (param, input) = self.inputs[span.source]
                    .take()
                    .ok_or_else(ApiError::internal_error)?;
                let source = match input {
                    Input::Image(plan, digest) => {
                        let pixels = plan
                            .prepare(|| {
                                anyhow::ensure!(!cancelled(), "cancelled");
                                Ok(())
                            })
                            .map_err(|_| invalid(&param, "invalid Qwen4 image"))?;
                        Source {
                            digest,
                            clock: None,
                            pixels,
                        }
                    }
                    Input::Video(clip) => Source {
                        digest: clip.digest,
                        clock: Some(clip.clock()),
                        pixels: clip.decode(cancelled).map_err(|e| refused(&param, e))?,
                    },
                };
                sources.push(source);
            }
            span.source = sources.len() - 1;
        }
        if sources.len() != self.inputs.len() {
            return Err(ApiError::internal_error());
        }
        Ok(Media {
            sources,
            spans,
            _lease: lease,
        })
    }
}
