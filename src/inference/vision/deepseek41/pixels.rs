//! DeepSeek-V4.1-Flash-1017 `image_processor.py`, starting at decoded RGB8.

use std::borrow::Cow;

use anyhow::{ensure, Result};
use half::bf16;
use image::RgbImage;

const PATCH: usize = 14;
const RATIO: usize = super::DOWNSAMPLE_RATIO as usize;
const MIN_PIXELS: u64 = 295_936;
// Exclude IMAGE_START and IMAGE_END, but include one newline per row.
const BUDGET: usize = super::MAX_IMAGE_TOKENS as usize - 2;

#[derive(Clone)]
pub struct PreparedImage {
    pub vit_h: usize,
    pub vit_w: usize,
    pub llm_h: usize,
    pub llm_w: usize,
    /// Contiguous [vit_h * vit_w, 3, 14, 14], in patch-row order.
    pub patches: Vec<bf16>,
    /// IMAGE_START=0, IMAGE=1, IMAGE_NEW_LINE=2, IMAGE_END=3.
    pub types: Vec<u8>,
}

fn grid(width: u32, height: u32) -> Result<(usize, usize)> {
    let area = u64::from(width) * u64::from(height);
    ensure!(area != 0, "deepseek41v: empty RGB image");
    let (mut w, mut h) = (f64::from(width), f64::from(height));
    if area < MIN_PIXELS {
        let scale = (MIN_PIXELS as f64 / area as f64).powf(0.5);
        // The solver uses these truncated dimensions, not the source ratio.
        w = (w * scale).trunc();
        h = (h * scale).trunc();
    }
    let mut rows = (h as usize).div_ceil(PATCH);
    let mut cols = (w as usize).div_ceil(PATCH);
    let fits =
        |rows: usize, cols: usize| rows.div_ceil(RATIO) <= BUDGET / (cols.div_ceil(RATIO) + 1);
    if !fits(rows, cols) {
        let aspect = h / w;
        let max_w = (BUDGET as f64 / aspect + 0.25).sqrt() - 0.5;
        let max_h = max_w * aspect;
        if max_w < 1.0 {
            return Ok((BUDGET / 2 * RATIO, RATIO));
        }
        if max_h < 1.0 {
            return Ok((RATIO, (BUDGET - 1) * RATIO));
        }
        let cell = (PATCH * RATIO) as f64;
        let beta = (max_w.floor() * cell / w).min(max_h.floor() * cell / h);
        rows = (h * beta / PATCH as f64).floor() as usize;
        cols = (w * beta / PATCH as f64).floor() as usize;
        ensure!(fits(rows, cols), "deepseek41v: image token budget exceeded");
    }
    Ok((rows, cols))
}

// Pillow ImageOps.contain and pad both use Python round (ties to even).
fn fit(rgb: &RgbImage, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let (w, h) = (f64::from(rgb.width()), f64::from(rgb.height()));
    let (src, dst) = (w / h, width as f64 / height as f64);
    let (fw, fh) = if src > dst {
        (width, (h / w * width as f64).round_ties_even() as usize)
    } else if src < dst {
        ((w / h * height as f64).round_ties_even() as usize, height)
    } else {
        (width, height)
    };
    let center = |gap: usize| (gap as f64 * 0.5).round_ties_even() as usize;
    (fw, fh, center(width - fw), center(height - fh))
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    } else {
        0.0
    }
}

// Pillow 13 libImaging/Resample.c: the source box is float, the kernel
// double. Keep one output coordinate's taps, not a source-sized tap table.
fn pass(src: &[u8], w: usize, h: usize, horizontal: bool, output: usize) -> Result<Vec<u8>> {
    const BITS: u32 = 22;
    // Byte strides along the filtered axis and between independent lines.
    let (input, lines, step, src_line, dst_line) = if horizontal {
        (w, h, 3, 3 * w, 3 * output)
    } else {
        (h, w, 3 * w, 3, 3)
    };
    let scale = f64::from(input as f32) / output as f64;
    let filter_scale = scale.max(1.0);
    let inv = 1.0 / filter_scale;
    let support = 2.0 * filter_scale;
    let capacity = input.min((2.0 * support).ceil() as usize + 1);
    let mut weights = Vec::new();
    let mut fixed = Vec::new();
    weights.try_reserve_exact(capacity)?;
    fixed.try_reserve_exact(capacity)?;
    let mut dst = Vec::new();
    dst.try_reserve_exact(3 * output * lines)?;
    dst.resize(3 * output * lines, 0);
    for i in 0..output {
        let center = (i as f64 + 0.5) * scale;
        let first = (center - support + 0.5) as usize;
        let end = input.min((center + support + 0.5) as usize);
        weights.clear();
        let mut sum = 0.0;
        for j in first..end {
            let value = cubic((j as f64 - center + 0.5) * inv);
            weights.push(value);
            sum += value;
        }
        fixed.clear();
        fixed.extend(
            weights
                .iter()
                .map(|&v| (v / sum * (1 << BITS) as f64).round() as i32),
        );
        for line in 0..lines {
            let mut acc = [1_i64 << (BITS - 1); 3];
            let mut pos = line * src_line + first * step;
            for &weight in &fixed {
                for c in 0..3 {
                    acc[c] += i64::from(src[pos + c]) * i64::from(weight);
                }
                pos += step;
            }
            let out = line * dst_line + i * step;
            for c in 0..3 {
                dst[out + c] = (acc[c] >> BITS).clamp(0, 255) as u8;
            }
        }
    }
    Ok(dst)
}

fn resize(rgb: &RgbImage, width: usize, height: usize) -> Result<Cow<'_, [u8]>> {
    // Extremely thin sources can round to an empty paste in ImageOps.pad.
    if width == 0 || height == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    let (mut w, mut h) = (rgb.width() as usize, rgb.height() as usize);
    let mut pixels = Cow::Borrowed(rgb.as_raw().as_slice());
    // Unlike Qwen's horizontal-first resize, Pillow 13 changes the order
    // on portrait reductions. Rounding/clipping between passes is observable.
    let vertical_first = h.saturating_sub(height) > 2 * w.saturating_sub(width);
    for horizontal in [!vertical_first, vertical_first] {
        if horizontal && w != width {
            pixels = Cow::Owned(pass(&pixels, w, h, true, width)?);
            w = width;
        } else if !horizontal && h != height {
            pixels = Cow::Owned(pass(&pixels, w, h, false, height)?);
            h = height;
        }
    }
    Ok(pixels)
}

/// Prepare one decoded RGB image for the pinned ViT and 3×3 aligner.
pub fn prepare(rgb: &RgbImage) -> Result<PreparedImage> {
    let (vit_h, vit_w) = grid(rgb.width(), rgb.height())?;
    let (llm_h, llm_w) = (vit_h.div_ceil(RATIO), vit_w.div_ceil(RATIO));
    let (width, height) = (vit_w * PATCH, vit_h * PATCH);
    let (fw, fh, left, top) = fit(rgb, width, height);
    let pixels = resize(rgb, fw, fh)?;
    let normalized: [bf16; 256] =
        std::array::from_fn(|v| bf16::from_f32((v as f32 / 255.0 - 0.5) / 0.5));
    // Write padded CHW patches directly. The token bound caps the output
    // at 1021 * 3² patches even for a panorama; no padded float image.
    let mut patches = Vec::new();
    patches.try_reserve_exact(width * height * 3)?;
    for py in (0..height).step_by(PATCH) {
        for px in (0..width).step_by(PATCH) {
            for c in 0..3 {
                for y in py..py + PATCH {
                    let sy = y.wrapping_sub(top);
                    if sy >= fh {
                        patches.extend([normalized[127]; PATCH]);
                        continue;
                    }
                    let row = &pixels[sy * fw * 3..][..fw * 3];
                    for x in px..px + PATCH {
                        let sx = x.wrapping_sub(left);
                        let value = if sx < fw { row[3 * sx + c] } else { 127 };
                        patches.push(normalized[value as usize]);
                    }
                }
            }
        }
    }
    let mut types = Vec::with_capacity(llm_h * (llm_w + 1) + 2);
    types.push(0);
    for _ in 0..llm_h {
        types.extend(std::iter::repeat_n(1, llm_w));
        types.push(2);
    }
    types.push(3);
    Ok(PreparedImage {
        vit_h,
        vit_w,
        llm_h,
        llm_w,
        patches,
        types,
    })
}
