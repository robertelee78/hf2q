//! T's CPU RGB8 bicubic path uses a different quantizer than PIL. Choose
//! one signed 16-bit coefficient precision per axis and round after *each*
//! pass. The 22-bit path used by the existing projectors is not equivalent.

use image::{Rgb, RgbImage};

use super::super::resize_bicubic::cubic_filter;

struct Axis {
    bits: u32,
    spans: Vec<(usize, std::ops::Range<usize>)>,
    taps: Vec<i16>,
}

impl Axis {
    fn new(input: usize, output: usize) -> Self {
        let scale = input as f64 / output as f64;
        let radius = 2.0 * scale.max(1.0);
        let mut spans = Vec::with_capacity(output);
        let mut weights = Vec::with_capacity(4 * input.max(output));
        let mut max_weight = 0.0_f64;
        for dest in 0..output {
            let center = (dest as f64 + 0.5) * scale;
            let first = (center - radius + 0.5) as usize;
            let last = input.min((center + radius + 0.5) as usize);
            let start = weights.len();
            weights.extend(
                (first..last).map(|i| cubic_filter((i as f64 - center + 0.5) / scale.max(1.0))),
            );
            let sum: f64 = weights[start..].iter().sum();
            for weight in &mut weights[start..] {
                *weight /= sum;
                max_weight = max_weight.max(*weight);
            }
            spans.push((first, start..weights.len()));
        }
        let mut bits = 0;
        while bits < 22 && (max_weight * (2_u32 << bits) as f64).round() <= i16::MAX as f64 {
            bits += 1;
        }
        let taps = weights
            .into_iter()
            .map(|w| (w * (1_u32 << bits) as f64).round() as i16)
            .collect();
        Self { bits, spans, taps }
    }

    fn pixel(&self, source: &[u8], offset: usize, step: usize, index: usize) -> Rgb<u8> {
        let (first, range) = &self.spans[index];
        let mut sums = [1_i32 << (self.bits - 1); 3];
        for (i, &weight) in self.taps[range.clone()].iter().enumerate() {
            let base = offset + (first + i) * step;
            for channel in 0..3 {
                sums[channel] += i32::from(weight) * i32::from(source[base + channel]);
            }
        }
        Rgb(sums.map(|v| (v >> self.bits).clamp(0, 255) as u8))
    }
}

pub(super) struct Resize {
    width: u32,
    height: u32,
    horizontal: Option<Axis>,
    vertical: Option<Axis>,
}

impl Resize {
    pub(super) fn new((w, h): (u32, u32), width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            horizontal: (w != width).then(|| Axis::new(w as usize, width as usize)),
            vertical: (h != height).then(|| Axis::new(h as usize, height as usize)),
        }
    }

    pub(super) fn apply(&self, mut source: RgbImage) -> RgbImage {
        if let Some(axis) = &self.horizontal {
            let stride = source.width() as usize * 3;
            source = RgbImage::from_fn(self.width, source.height(), |x, y| {
                axis.pixel(source.as_raw(), y as usize * stride, 3, x as usize)
            });
        }
        if let Some(axis) = &self.vertical {
            let stride = self.width as usize * 3;
            source = RgbImage::from_fn(self.width, self.height, |x, y| {
                axis.pixel(source.as_raw(), x as usize * 3, stride, y as usize)
            });
        }
        source
    }
}
