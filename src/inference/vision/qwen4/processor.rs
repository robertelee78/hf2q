//! V1 starts from a bounded image or V0-verified CFR metadata and decoded
//! top-left RGB8 frames. Container validation and aggregate request admission
//! are not inferred from decoded pixels.

use anyhow::{ensure, Result};
use image::{ImageFormat, RgbImage};
use sha2::{Digest, Sha256};

use super::resize::Resize;

pub(super) const PATCH: usize = 16;
pub(super) const PATCH_WIDTH: usize = 3 * 2 * PATCH * PATCH;
const IMAGE_PIXELS: usize = 16_777_216;
const VIDEO_PIXELS: usize = 25_165_824;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub temporal: usize,
    pub height: usize,
    pub width: usize,
}

impl Grid {
    pub(super) fn rows(self) -> Result<usize> {
        ensure!(
            (1..=61).contains(&self.temporal)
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

/// Preserve decoded and resampled frame identities separately. The temporal
/// repeat is explicit; for an image both stem slices have the same identity.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct FrameIdentity {
    pub index: usize,
    pub decoded_sha256: String,
    pub resized_sha256: String,
}

pub struct Prepared {
    grid: Grid,
    pub(super) patches: Vec<f32>,
    frames: Vec<FrameIdentity>,
}

impl Prepared {
    pub fn grid(&self) -> Grid {
        self.grid
    }
    pub fn frames(&self) -> &[FrameIdentity] {
        &self.frames
    }
    pub fn patches(&self) -> &[f32] {
        &self.patches
    }
    pub fn tokens(&self) -> usize {
        self.patches.len() / (4 * PATCH_WIDTH)
    }
}

fn grid(width: u32, height: u32, padded: usize) -> Result<Grid> {
    let w = width as usize;
    let h = height as usize;
    ensure!(
        w > 0 && h > 0 && w.max(h) <= 200 * w.min(h),
        "invalid Qwen4 image aspect ratio"
    );
    let (min, max) = if padded == 1 {
        (65_536, IMAGE_PIXELS)
    } else {
        (4096, VIDEO_PIXELS)
    };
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

pub fn prepare_image(bytes: &[u8]) -> Result<Prepared> {
    ImagePlan::new(bytes)?.prepare(|| Ok(()))
}

pub(crate) struct ImagePlan<T> {
    encoded: T,
    size: (u32, u32),
    pub grid: Grid,
    format: ImageFormat,
}

impl<T: AsRef<[u8]>> ImagePlan<T> {
    pub(crate) fn new(encoded: T) -> Result<Self> {
        let bytes = encoded.as_ref();
        ensure!(
            bytes.len() <= super::super::MAX_ENCODED_IMAGE_BYTES,
            "oversize Qwen4 image"
        );
        let format = image::guess_format(bytes)?;
        ensure!(
            matches!(format, ImageFormat::Png | ImageFormat::Jpeg),
            "Qwen4 requires a PNG or JPEG image"
        );
        let (w, h) = super::super::preprocess::validate_decode_dimensions(bytes)?;
        let grid = grid(w, h, 1)?;
        Ok(Self {
            encoded,
            size: (w, h),
            grid,
            format,
        })
    }

    pub(crate) fn prepare(self, check: impl Fn() -> Result<()>) -> Result<Prepared> {
        check()?;
        let mut reader = image::ImageReader::with_format(
            std::io::Cursor::new(self.encoded.as_ref()),
            self.format,
        );
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(256 << 20);
        reader.limits(limits);
        let rgb = reader.decode()?.into_rgb8();
        prepare(
            self.size,
            self.grid,
            &[0],
            std::iter::once(Ok((0, rgb))),
            check,
        )
    }
}

#[derive(Debug)]
pub struct VideoPlan {
    size: (u32, u32),
    grid: Grid,
    indices: Vec<usize>,
    timestamps: Vec<String>,
}

impl VideoPlan {
    /// Input is the *source* clock, not the requested sampling FPS. The V0
    /// decoder must already have checked all sample durations and PTS.
    pub fn new(
        width: u32,
        height: u32,
        count: usize,
        timescale: u32,
        duration: u32,
        nominal_fps: f32,
    ) -> Result<Self> {
        ensure!(
            (32..=1920).contains(&width)
                && (32..=1920).contains(&height)
                && width % 2 == 0
                && height % 2 == 0
                && width * height <= 2_073_600,
            "unsupported Qwen4 video dimensions"
        );
        ensure!(
            (2..=1800).contains(&count) && count * (width * height) as usize <= 300_000_000,
            "Qwen4 video frame/pixel limit"
        );
        let (s, d) = (u64::from(timescale), u64::from(duration));
        ensure!(
            s > 0 && d > 0 && s <= 60 * d && count as u64 * d <= 60 * s,
            "invalid or over-limit Qwen4 source clock"
        );
        let rate = s as f64 / d as f64;
        ensure!(
            nominal_fps == rate as f32,
            "Qwen4 video FPS missing or inconsistent with source clock"
        );
        let k = count.min(((count as f64 / rate * 2.) as usize).clamp(4, 768));
        let padded = k.next_multiple_of(2);
        ensure!(padded <= 122, "Qwen4 sampled frame limit");
        let step = (count - 1) as f64 / (k - 1) as f64;
        let mut indices: Vec<_> = (0..k - 1)
            .map(|i| (i as f64 * step).round_ties_even() as usize)
            .collect();
        indices.push(count - 1);
        let timestamps = indices
            .chunks(2)
            .map(|pair| {
                let t = (pair[0] as f64 / rate + pair[pair.len() - 1] as f64 / rate) / 2.;
                format!("<{t:.1} seconds>")
            })
            .collect();
        Ok(Self {
            size: (width, height),
            grid: grid(width, height, padded)?,
            indices,
            timestamps,
        })
    }

    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn timestamps(&self) -> &[String] {
        &self.timestamps
    }
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Accept *only* the requested, ordered samples. Keep at most one pair
    /// of RGB rasters in memory. Consume to EOF to propagate late failures.
    pub fn prepare(
        &self,
        frames: impl IntoIterator<Item = Result<(usize, RgbImage)>>,
    ) -> Result<Prepared> {
        self.prepare_with(frames.into_iter(), || Ok(()))
    }

    pub(super) fn prepare_with(
        &self,
        frames: impl Iterator<Item = Result<(usize, RgbImage)>>,
        check: impl Fn() -> Result<()>,
    ) -> Result<Prepared> {
        prepare(self.size, self.grid, &self.indices, frames, check)
    }
}

fn prepare(
    size: (u32, u32),
    grid: Grid,
    indices: &[usize],
    mut input: impl Iterator<Item = Result<(usize, RgbImage)>>,
    check: impl Fn() -> Result<()>,
) -> Result<Prepared> {
    check()?;
    let rows = grid.rows()?;
    let resize = Resize::new(
        size,
        (grid.width * PATCH) as u32,
        (grid.height * PATCH) as u32,
    );
    check()?;
    let mut frames = Vec::with_capacity(2 * grid.temporal);
    check()?;
    let mut patches = Vec::new();
    patches
        .try_reserve_exact(rows * PATCH_WIDTH)
        .map_err(|_| super::video::Refusal::Capacity)?;
    for pair in indices.chunks(2) {
        let mut next = |expected: usize| -> Result<RgbImage> {
            let (index, rgb) = input
                .next()
                .ok_or_else(|| anyhow::anyhow!("missing Qwen4 frame {expected}"))??;
            ensure!(
                index == expected && rgb.dimensions() == size,
                "wrong Qwen4 frame identity or geometry at {expected}"
            );
            let decoded_sha256 = format!("{:x}", Sha256::digest(rgb.as_raw()));
            check()?;
            let resized = resize.apply(rgb);
            frames.push(FrameIdentity {
                index,
                decoded_sha256,
                resized_sha256: format!("{:x}", Sha256::digest(resized.as_raw())),
            });
            Ok(resized)
        };
        let first = next(pair[0])?;
        let second = pair.get(1).map(|i| next(*i)).transpose()?;
        if second.is_none() {
            frames.push(frames[frames.len() - 1].clone());
        }
        check()?;
        for i in 0..grid.height * grid.width {
            let [y, x] = grid.coords(i);
            for channel in 0..3 {
                for rgb in [&first, second.as_ref().unwrap_or(&first)] {
                    for dy in 0..PATCH {
                        let start = 3 * ((y * PATCH + dy) * grid.width + x) * PATCH;
                        let row = &rgb.as_raw()[start..start + 3 * PATCH];
                        // T fuses the rescale into the mean and standard deviation.
                        patches.extend(
                            row.chunks_exact(3)
                                .map(|p| (p[channel] as f32 - 127.5) / 127.5),
                        );
                    }
                }
            }
        }
    }
    ensure!(input.next().transpose()?.is_none(), "extra Qwen4 frame");
    check()?;
    Ok(Prepared {
        grid,
        patches,
        frames,
    })
}
