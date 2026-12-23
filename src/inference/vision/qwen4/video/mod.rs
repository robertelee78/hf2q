//! ADR-069 V0. A clip can only be decoded after *all* clips have passed
//! compressed preflight. Keep the files alive across both reader passes.
#[cfg(target_os = "macos")]
mod apple;
mod mp4;
#[cfg(target_os = "macos")]
mod storage;
#[cfg(test)]
mod tests;

use super::{Grid, Prepared, VideoPlan};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    Invalid,
    Unsupported,
    Timing,
    Limit,
    Capacity,
    Cancelled,
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Qwen4 video: {self:?}")
    }
}
impl std::error::Error for Refusal {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Metadata {
    width: u32,
    height: u32,
    coded_width: u32,
    coded_height: u32,
    count: usize,
    timescale: u32,
    duration: u32,
}

type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);
fn check(cancelled: Cancel<'_>) -> Result<(), Refusal> {
    if cancelled() {
        Err(Refusal::Cancelled)
    } else {
        Ok(())
    }
}

// Check canonical padding, alphabet and unused low bits *before* binary allocation.
fn binary_len(data: &str) -> Result<usize, Refusal> {
    let bytes = data.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(Refusal::Invalid);
    }
    let padding = if bytes.ends_with(b"==") {
        2
    } else {
        usize::from(bytes.ends_with(b"="))
    };
    let symbols = &bytes[..bytes.len() - padding];
    if !symbols
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || matches!(*c, b'+' | b'/'))
    {
        return Err(Refusal::Invalid);
    }
    let last = symbols[symbols.len() - 1];
    if (padding == 2 && !b"AQgw".contains(&last))
        || (padding == 1 && !b"AEIMQUYcgkosw048".contains(&last))
    {
        return Err(Refusal::Invalid);
    }
    Ok(bytes.len() / 4 * 3 - padding)
}

#[derive(Default)]
struct Sizes {
    bytes: usize,
    count: usize,
}
#[derive(Default)]
pub(crate) struct Inputs<'a> {
    sizes: Sizes,
    files: Vec<(&'a str, usize)>,
}
impl<'a> Inputs<'a> {
    pub(crate) fn push(&mut self, data: &'a str) -> Result<(), Refusal> {
        let n = self.sizes.add(data)?;
        self.files.push((data, n));
        Ok(())
    }
}
impl Sizes {
    fn add(&mut self, data: &str) -> Result<usize, Refusal> {
        let n = binary_len(data)?;
        if self.count == 2 || n > 4 << 20 || self.bytes + n > 5 << 20 {
            return Err(Refusal::Limit);
        }
        self.count += 1;
        self.bytes += n;
        Ok(n)
    }
}

#[derive(Default)]
struct Budget {
    frames: usize,
    pixels: usize,
    padded: usize,
    resized: usize,
    surfaces: usize,
    // At most two u32 timebases and 1800 samples: exact products fit in u128.
    duration: Option<(u128, u128)>,
}
impl Budget {
    fn source(&mut self, m: Metadata) -> Result<(), Refusal> {
        let (s, d) = (u128::from(m.timescale), u128::from(m.duration));
        if s == 0 || d == 0 {
            return Err(Refusal::Timing);
        }
        let (n, z) = self.duration.unwrap_or((0, 1));
        let sum = n * s + (m.count as u128) * d * z;
        if s > 60 * d || sum > 60 * s * z {
            return Err(Refusal::Limit);
        }
        self.duration = Some((sum, s * z));
        let (w, h) = (m.coded_width as usize, m.coded_height as usize);
        self.frames += m.count;
        self.pixels += m.count * w * h;
        if self.frames > 1800 || self.pixels > 300_000_000 {
            return Err(Refusal::Limit);
        }
        self.surfaces = self
            .surfaces
            .max(h * (2 * (4 * w).next_multiple_of(256) + 3 * w));
        Ok(())
    }
    fn processor(&mut self, grid: Grid) -> Result<(), Refusal> {
        let frames = 2 * grid.temporal;
        self.padded += frames;
        self.resized += frames * grid.height * grid.width * super::processor::PATCH.pow(2);
        if self.padded > 122 || self.resized > 25_165_824 {
            return Err(Refusal::Limit);
        }
        Ok(())
    }
    fn staging(&self, body: usize, sizes: &Sizes) -> Result<usize, Refusal> {
        let bytes = 2 * body
            + 2 * sizes.bytes
            + 262144
            + 64 * (self.frames + sizes.count)
            + self.surfaces
            + 15 * self.resized
            + 8192 * (self.resized / 2048);
        if bytes > 640 << 20 {
            return Err(Refusal::Limit);
        }
        Ok(bytes)
    }
}

pub(crate) struct Clip {
    pub plan: VideoPlan,
    pub digest: [u8; 32],
    meta: Metadata,
    #[cfg(target_os = "macos")]
    file: storage::File,
}
impl Clip {
    pub(crate) fn clock(&self) -> (u32, u32) {
        (self.meta.timescale, self.meta.duration)
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn decode(&self, cancelled: Cancel<'_>) -> Result<Prepared, Refusal> {
        check(cancelled)?;
        let frames = apple::frames(self.file.path(), self.meta, self.plan.indices(), cancelled)?;
        let result = self
            .plan
            .prepare_with(frames.map(|f| f.map_err(anyhow::Error::new)), || {
                Ok(check(cancelled)?)
            });
        result.map_err(|e| e.downcast::<Refusal>().unwrap_or(Refusal::Invalid))
    }
    #[cfg(not(target_os = "macos"))]
    pub(crate) fn decode(&self, _: Cancel<'_>) -> Result<Prepared, Refusal> {
        Err(Refusal::Unsupported)
    }
}

pub(crate) struct Batch {
    pub clips: Vec<Clip>,
    /// Includes the two actual CVPixelBuffer tails; excludes decoder-private memory.
    pub bytes: usize,
}

/// Return the ordinal of the failing video, never its path or contents.
#[cfg(target_os = "macos")]
pub(crate) fn inspect(
    body: usize,
    inputs: Inputs<'_>,
    cancelled: Cancel<'_>,
) -> Result<Batch, (usize, Refusal)> {
    let Inputs { sizes, files: data } = inputs;
    if body > 8 << 20 {
        return Err((0, Refusal::Limit));
    }
    // Reserve *all* backing space before writing the first byte.
    let files = data
        .iter()
        .enumerate()
        .map(|(i, &(_, n))| {
            check(cancelled)
                .and_then(|_| storage::reserve(n))
                .map_err(|e| (i, e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut budget = Budget::default();
    let mut clips = Vec::with_capacity(data.len());
    for (i, (pending, &(encoded, _))) in files.into_iter().zip(&data).enumerate() {
        let clip = (|| {
            let (file, meta, digest) = pending.write(encoded, cancelled)?;
            budget.source(meta)?;
            check(cancelled)?;
            let fps = apple::inspect(file.path(), meta, cancelled)?;
            if fps != (f64::from(meta.timescale) / f64::from(meta.duration)) as f32 {
                return Err(Refusal::Timing);
            }
            check(cancelled)?;
            let plan = VideoPlan::new(
                meta.width,
                meta.height,
                meta.count,
                meta.timescale,
                meta.duration,
                fps,
            )
            .map_err(|_| Refusal::Limit)?;
            budget.processor(plan.grid())?;
            Ok(Clip {
                plan,
                digest,
                meta,
                file,
            })
        })()
        .map_err(|e| (i, e))?;
        clips.push(clip);
    }
    let bytes = if data.is_empty() {
        0
    } else {
        budget
            .staging(body, &sizes)
            .map_err(|e| (data.len() - 1, e))?
            + 2 * apple::SURFACE_TAIL
    };
    Ok(Batch { clips, bytes })
}
#[cfg(not(target_os = "macos"))]
pub(crate) fn inspect(
    _: usize,
    inputs: Inputs<'_>,
    _: Cancel<'_>,
) -> Result<Batch, (usize, Refusal)> {
    if !inputs.files.is_empty() {
        return Err((0, Refusal::Unsupported));
    }
    Ok(Batch {
        clips: Vec::new(),
        bytes: 0,
    })
}
