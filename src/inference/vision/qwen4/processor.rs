//! From an image or video to the normalized patches the encoder reads.

use anyhow::{ensure, Result};
use image::RgbImage;

use super::resize::Resize;

pub(super) const PATCH: usize = 16;
pub(super) const PATCH_WIDTH: usize = 3 * 2 * PATCH * PATCH;
pub(super) const IMAGE_PATCHES: usize = 65_536;
const IMAGE_PIXELS: usize = IMAGE_PATCHES * PATCH * PATCH;
const VIDEO_PIXELS: usize = 25_165_824;
/// Of all frame pairs together.
pub(crate) const VIDEO_PATCHES: usize = VIDEO_PIXELS / (2 * PATCH * PATCH);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Grid {
    pub temporal: usize,
    pub height: usize,
    pub width: usize,
}

impl Grid {
    pub(super) fn rows(self) -> Result<usize> {
        ensure!(
            (1..=384).contains(&self.temporal)
                && self.height > 0
                && self.width > 0
                && self.height % 2 == 0
                && self.width % 2 == 0,
            "invalid Qwen4 temporal or spatial merge grid"
        );
        self.temporal
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(self.width))
            .filter(|n| *n <= IMAGE_PIXELS / (PATCH * PATCH))
            .ok_or_else(|| anyhow::anyhow!("Qwen4 patch grid exceeds processor bounds"))
    }

    /// Patch order is shared by pixels, learned position interpolation and
    /// RoPE, and repeats unchanged for each temporal pair.
    pub(super) fn coords(self, within: usize) -> [usize; 2] {
        let block = within / 4;
        let columns = self.width / 2;
        [
            2 * (block / columns) + (within / 2) % 2,
            2 * (block % columns) + within % 2,
        ]
    }
}

/// Normalized patches, ready for the encoder.
pub(crate) struct Prepared {
    grid: Grid,
    patches: Vec<f32>,
}

impl Prepared {
    pub(crate) fn grid(&self) -> Grid {
        self.grid
    }
    pub(crate) fn patches(&self) -> &[f32] {
        &self.patches
    }
}

/// `most` limits the patches of one picture.
fn grid(width: u32, height: u32, padded: usize, most: usize) -> Result<Grid> {
    let w = width as usize;
    let h = height as usize;
    ensure!(
        w > 0 && h > 0 && w.max(h) <= 200 * w.min(h),
        "an image or video side cannot be more than 200 times the other"
    );
    let (min, max) = if padded == 1 {
        (65_536, IMAGE_PIXELS)
    } else {
        (4096, VIDEO_PIXELS)
    };
    let max = max.min(padded * most * PATCH * PATCH);
    let align = |x: usize| (x as f64 / 32.).round_ties_even() as usize * 32;
    let (mut rh, mut rw) = (align(h), align(w));
    let pixels = padded * h * w;
    let rounded = padded * rh * rw;
    if rounded > max {
        let beta = (pixels as f64 / max as f64).sqrt();
        let down = |x: usize| 32 * ((x as f64 / beta / 32.).floor() as usize).max(1);
        (rh, rw) = (down(h), down(w));
    } else if rounded < min {
        let beta = (min as f64 / pixels as f64).sqrt();
        let up = |x: usize| 32 * (x as f64 * beta / 32.).ceil() as usize;
        (rh, rw) = (up(h), up(w));
    }
    ensure!(
        padded * rh * rw <= max,
        "Qwen4 resized pixel limit exceeded"
    );
    Ok(Grid {
        temporal: padded.div_ceil(2),
        height: rh / PATCH,
        width: rw / PATCH,
    })
}

/// Reads the header only.
pub(crate) struct ImagePlan {
    size: (u32, u32),
    grid: Grid,
}

impl ImagePlan {
    pub(crate) fn new(bytes: &[u8], most: usize) -> Result<Self> {
        ensure!(
            bytes.len() <= super::super::MAX_ENCODED_IMAGE_BYTES,
            "the image file is too large"
        );
        let size = super::super::preprocess::validate_decode_dimensions(bytes)?;
        Ok(Self {
            size,
            grid: grid(size.0, size.1, 1, most)?,
        })
    }

    pub(crate) fn grid(&self) -> Grid {
        self.grid
    }

    pub(crate) fn prepare(&self, bytes: &[u8]) -> Result<Prepared> {
        let rgb = super::super::preprocess::decode_rgb(bytes)?;
        let mut patches = Patches::new(self.size, self.grid)?;
        patches.pair(&patches.resize.apply(rgb), None);
        Ok(patches.done)
    }
}

/// Two frames a second, at least four and at most 768, spread evenly from the
/// first to the last frame.
#[derive(Debug)]
pub(crate) struct VideoPlan {
    size: (u32, u32),
    grid: Grid,
    times: Vec<f64>,
    timestamps: Vec<String>,
}

impl VideoPlan {
    pub(crate) fn new(size: (u32, u32), duration: f64, fps: f64, most: usize) -> Result<Self> {
        ensure!(
            duration.is_finite() && duration > 0. && fps.is_finite() && fps > 0.,
            "the video has no frames"
        );
        let count = ((duration * fps).round() as usize).max(1);
        // The decoder scales down anything over 4K, so memory stays bounded.
        let over = (size.0 as f64 * size.1 as f64 / (3840. * 2160.)).sqrt();
        let size = if over > 1. {
            let down = |x: u32| ((x as f64 / over) as u32).max(1);
            (down(size.0), down(size.1))
        } else {
            size
        };
        let k = ((count as f64 / fps * 2.) as usize)
            .clamp(4, 768)
            .min(count);
        let step = (count - 1) as f64 / (k - 1).max(1) as f64;
        let indices: Vec<_> = (0..k)
            .map(|i| (i as f64 * step).round_ties_even().min((count - 1) as f64))
            .collect();
        let timestamps = indices
            .chunks(2)
            .map(|pair| {
                let t = (pair[0] / fps + pair[pair.len() - 1] / fps) / 2.;
                format!("<{t:.1} seconds>")
            })
            .collect();
        Ok(Self {
            size,
            grid: grid(size.0, size.1, k.next_multiple_of(2), most)?,
            // The middle of a frame is safe from rounding.
            times: indices.iter().map(|i| (i + 0.5) / fps).collect(),
            timestamps,
        })
    }

    pub(crate) fn timestamps(&self) -> &[String] {
        &self.timestamps
    }
    pub(crate) fn grid(&self) -> Grid {
        self.grid
    }

    pub(crate) fn prepare(
        &self,
        file: &super::video::File,
        stop: &dyn Fn() -> bool,
    ) -> Result<Prepared> {
        let mut patches = Patches::new(self.size, self.grid)?;
        let mut first = None;
        file.read(self.size, &self.times, &mut |frame| {
            ensure!(!stop(), "cancelled");
            let frame = patches.resize.apply(frame);
            match first.take() {
                None => first = Some(frame),
                Some(first) => patches.pair(&first, Some(&frame)),
            }
            Ok(())
        })?;
        if let Some(last) = first {
            patches.pair(&last, None);
        }
        ensure!(
            patches.done.patches.len() == self.grid.rows()? * PATCH_WIDTH,
            "the video ended early"
        );
        Ok(patches.done)
    }
}

struct Patches {
    resize: Resize,
    done: Prepared,
}

impl Patches {
    fn new(size: (u32, u32), grid: Grid) -> Result<Self> {
        let mut patches = Vec::new();
        patches.try_reserve_exact(grid.rows()? * PATCH_WIDTH)?;
        Ok(Self {
            resize: Resize::new(
                size,
                (grid.width * PATCH) as u32,
                (grid.height * PATCH) as u32,
            ),
            done: Prepared { grid, patches },
        })
    }

    /// A lone frame fills both halves of its pair.
    fn pair(&mut self, first: &RgbImage, second: Option<&RgbImage>) {
        let Prepared { grid, patches } = &mut self.done;
        for i in 0..grid.height * grid.width {
            let [y, x] = grid.coords(i);
            for channel in 0..3 {
                for rgb in [first, second.unwrap_or(first)] {
                    for dy in 0..PATCH {
                        let start = 3 * ((y * PATCH + dy) * grid.width + x) * PATCH;
                        let row = &rgb.as_raw()[start..start + 3 * PATCH];
                        // The rescale is fused into the mean and deviation.
                        patches.extend(
                            row.chunks_exact(3)
                                .map(|p| (p[channel] as f32 - 127.5) / 127.5),
                        );
                    }
                }
            }
        }
    }
}
