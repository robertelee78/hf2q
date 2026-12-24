use anyhow::{ensure, Context, Result};
use mlx_native::MlxBuffer;

use super::math::{bf, Compute, Trace};
use super::{Dimensions, OFFICIAL};

const PATCH: usize = 20;
const BLOCK: usize = 2 * PATCH;
pub(super) const CHANNELS: usize = PATCH * PATCH * 3;
// The serial F32 projection consumes complete 32-channel blocks.
pub(super) const STRIDE: usize = CHANNELS.next_multiple_of(32);
const CONTEXT: usize = 1 << 20;
const SCORE_ELEMENTS: usize = (32 << 20) / 4;

/// Decoded, native-resolution, tightly packed RGB or RGBA. `grid` is the
/// processor's claimed [frames, merged rows, merged columns] for THIS image.
#[derive(Clone, Copy)]
pub struct Image<'a> {
    pub bytes: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub grid: [usize; 3],
}

/// Borrowing the complete slice prevents changing a grid after admission.
pub struct Batch<'a> {
    pub(super) images: &'a [Image<'a>],
    pub tokens: usize,
    pub payload_bytes: usize,
}

impl<'a> Batch<'a> {
    /// Check the LAST image too, before opening a descriptor, placing weights
    /// or encoding any of the earlier images. The caller owns decoded media,
    /// allocator overhead, non-vision allocations and the host safety reserve.
    pub fn admit(
        images: &'a [Image<'a>],
        remaining_tokens: usize,
        allowance: usize,
    ) -> Result<Self> {
        ensure!(!images.is_empty(), "empty Inkling image batch");
        let mut tokens = 0usize;
        let mut largest = 0usize;
        for image in images {
            let [_, rows, cols] = image.grid;
            ensure!(
                image.height > 0
                    && image.width > 0
                    && matches!(image.channels, 3 | 4)
                    && image.grid == [1, image.height.div_ceil(BLOCK), image.width.div_ceil(BLOCK)],
                "invalid Inkling still-image grid"
            );
            ensure!(
                image
                    .height
                    .checked_mul(image.width)
                    .and_then(|n| n.checked_mul(image.channels))
                    == Some(image.bytes.len()),
                "invalid Inkling decoded pixel extent"
            );
            let count = rows.checked_mul(cols).context("image grid overflow")?;
            tokens = tokens.checked_add(count).context("image token overflow")?;
            ensure!(
                tokens <= remaining_tokens.min(CONTEXT),
                "context_length_exceeded: Inkling image rows"
            );
            largest = largest.max(count);
        }
        // The context bound above also bounds every following product on arm64.
        let payload_bytes = OFFICIAL.payload_bytes(tokens, 1 + 4 * largest);
        ensure!(
            payload_bytes <= allowance,
            "Inkling vision exceeds payload allowance"
        );
        Ok(Self {
            images,
            tokens,
            payload_bytes,
        })
    }
}

/// Peak for one tower and one live image, including its returned Metal
/// buffer. The target plan owns the C2 page cache and allocator/driver
/// margin. Decoded inputs and retained host copies are separate owners.
pub(crate) fn serving_bytes(tokens: usize) -> usize {
    assert!(tokens <= CONTEXT);
    // One Apple Silicon page of rounding per weight and up to 16 live
    // scratch roots (including host vectors); views share their storage.
    let rounding = (OFFICIAL.tensor_count() + 16) * (16 << 10);
    OFFICIAL.payload_bytes(tokens, 1 + 4 * tokens) + rounding
}

/// The first adapter weight and the unmerged FFN expansion dominate all
/// other single allocations, including the query-tiled score matrix.
pub(crate) fn largest_buffer(tokens: usize) -> usize {
    assert!(tokens <= CONTEXT);
    let expanded = 4 * OFFICIAL.width;
    4 * expanded * expanded.max(1 + 4 * tokens)
}

impl Dimensions {
    pub(super) fn tensor_count(self) -> usize {
        8 + 18 * self.depth
    }

    pub(super) fn query_tile(self, rows: usize) -> usize {
        let elements_per_row = self.heads * rows.next_multiple_of(32);
        (SCORE_ELEMENTS / elements_per_row).clamp(1, rows)
    }

    fn payload_bytes(self, tokens: usize, rows: usize) -> usize {
        let w = self.width;
        let resident =
            w * (STRIDE + 1024 + 4 + 16 * w + 4 * self.output + self.depth * (12 * w + 15));
        // Weights include host vectors and widened Metal matrices. Allow
        // simultaneous BF16 input and F32 staging for the largest (mm.0).
        let placement = (4 * w).pow(2) * (2 + 4);
        // Bound every smaller image too: the exact query tile shrinks in
        // steps. Even when one score row exceeds the cap it must still fit.
        4 * resident + self.execution_bytes(tokens, rows).max(placement)
    }

    pub(super) fn execution_bytes(self, tokens: usize, rows: usize) -> usize {
        let n = rows.next_multiple_of(32);
        let score_row = self.heads * n;
        let scores = (rows * score_row).min(SCORE_ELEMENTS.max(score_row));
        // All outputs plus one image's state, rotary table, QKV, padded
        // transposes, tile inputs/outputs and FFN expansion.
        4 * (tokens * self.output + 12 * n * self.width + scores)
    }
}

/// What the processor shows for a pixel at (`x`, `y`).
pub(crate) fn on_checkerboard(x: usize, y: usize, [r, g, b, alpha]: [u8; 4]) -> [u8; 3] {
    let bg = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
    let alpha = u32::from(alpha);
    [r, g, b].map(|c| ((u32::from(c) * alpha + bg * (255 - alpha) + 127) / 255) as u8)
}

impl Image<'_> {
    pub(super) fn count(self) -> usize {
        self.grid[1] * self.grid[2]
    }

    fn pixel(self, y: usize, x: usize) -> [f32; 3] {
        if y >= self.height || x >= self.width {
            return [(-1.0 - 127.5) / 127.5; 3];
        }
        let start = (y * self.width + x) * self.channels;
        let data = &self.bytes[start..start + self.channels];
        let alpha = data.get(3).copied().unwrap_or(255);
        on_checkerboard(x, y, [data[0], data[1], data[2], alpha])
            .map(|rgb| (f32::from(rgb) - 127.5) / 127.5)
    }

    pub(super) fn patches(self, ctx: &Compute, trace: &mut Trace<'_>) -> Result<MlxBuffer> {
        let [_, rows, cols] = self.grid;
        let count = self.count();
        let mut flat = ctx.alloc(4 * count, STRIDE)?;
        let dst = flat.as_mut_slice::<f32>()?;
        // Only the diagnostic needs the unrounded block-major pixel tape.
        let mut pixels = trace.enabled().then(|| vec![0f32; count * 4 * CHANNELS]);
        for block in 0..count {
            for y in 0..BLOCK {
                for x in 0..BLOCK {
                    let rgb = self.pixel(block / cols * BLOCK + y, block % cols * BLOCK + x);
                    let patch = block * 4 + (y / PATCH) * 2 + x / PATCH;
                    let i = patch * STRIDE + (y % PATCH * PATCH + x % PATCH) * 3;
                    dst[i..i + 3].copy_from_slice(&rgb.map(bf));
                    if let Some(tape) = pixels.as_mut() {
                        let j = ((block * BLOCK + y) * BLOCK + x) * 3;
                        tape[j..j + 3].copy_from_slice(&rgb);
                    }
                }
            }
        }
        if let Some(values) = pixels {
            trace.i64("grid", &[3], &[1, rows as i64, cols as i64])?;
            trace.f32("pixels", &[count, BLOCK, BLOCK, 3], &values)?;
        }
        Ok(flat)
    }
}

/// One class at the origin. All subsequent rows are one-based native
/// coordinates in 2×2 raster groups, not the language token coordinates.
pub(super) fn position(i: usize, cols: usize) -> [usize; 2] {
    if i == 0 {
        return [0, 0];
    }
    let patch = i - 1;
    let block = patch / 4;
    [
        1 + 2 * (block / cols) + patch / 2 % 2,
        1 + 2 * (block % cols) + patch % 2,
    ]
}

fn taps(index: usize, count: usize) -> [(usize, f32); 2] {
    let src = (index as f32 + 0.5) * 32. / count as f32 - 0.5;
    let base = src.floor();
    let delta = src - base;
    std::array::from_fn(|i| {
        (
            (base as i32 + i as i32).clamp(0, 31) as usize,
            1. - (delta - i as f32).abs(),
        )
    })
}

pub(super) fn interpolate(grid: [usize; 3], table: &[f32], w: usize, dst: &mut [f32]) {
    let [_, rows, cols] = grid;
    for (i, row) in dst.chunks_exact_mut(w).enumerate() {
        let [y, x] = position(i + 1, cols);
        let ys = taps(y - 1, 2 * rows);
        let xs = taps(x - 1, 2 * cols);
        // `dst` is a fresh zeroed allocation. Retain the four clamped
        // samples separately, even if two refer to the same table entry.
        for (r, wy) in ys {
            for (c, wx) in xs {
                let start = (32 * r + c) * w;
                for (v, &p) in row.iter_mut().zip(&table[start..start + w]) {
                    *v += (wy * wx) * p;
                }
            }
        }
        for v in row {
            *v = bf(*v);
        }
    }
}
