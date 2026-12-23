//! Two serial passes over an already preflighted private file. The native
//! handle never borrows the file path, cancellation callback or RGB storage.

use super::{Metadata, Refusal};
use image::RgbImage;
use std::{ffi::c_void, os::unix::ffi::OsStrExt, path::Path, ptr::NonNull};

/// CoreVideo reports this much storage beyond stride × height on each of
/// the two charged BGRA surfaces. Admission reserves both tails separately.
pub(super) const SURFACE_TAIL: usize = 64;

#[repr(C)]
struct Spec {
    width: u32,
    height: u32,
    timescale: u32,
    duration: u32,
    count: usize,
    surface_bytes: usize,
}

#[link(name = "hf2q_video_reader", kind = "static")]
#[link(name = "objc")]
#[link(name = "AVFoundation", kind = "framework")]
#[link(name = "Foundation", kind = "framework")]
#[link(name = "CoreFoundation", kind = "framework")]
#[link(name = "CoreMedia", kind = "framework")]
#[link(name = "CoreVideo", kind = "framework")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn hf2q_video_create(path: *const u8, len: isize, spec: Spec, decode: bool) -> *mut c_void;
    fn hf2q_video_wait(handle: *mut c_void) -> bool;
    fn hf2q_video_poll(handle: *mut c_void, fps: *mut f32) -> i32;
    fn hf2q_video_read(handle: *mut c_void, target: usize);
    fn hf2q_video_rgb(handle: *mut c_void, dst: *mut u8, len: usize) -> i32;
    fn hf2q_video_destroy(handle: *mut c_void);
}

// apple.m: a ready read owns one selected pixel buffer. Skip includes both
// zero-sample framework markers and validated but unselected data samples.
const READY: i32 = 0;
const PENDING: i32 = 1;
const SKIP: i32 = 2;
const END: i32 = 3;

fn failure(status: i32) -> Refusal {
    match status {
        -2 => Refusal::Unsupported,
        -3 => Refusal::Timing,
        -4 => Refusal::Limit,
        -5 => Refusal::Capacity,
        _ => Refusal::Invalid,
    }
}

struct Reader<'a> {
    handle: NonNull<c_void>,
    cancelled: &'a (dyn Fn() -> bool + Sync),
    fps: f32,
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        // SAFETY: unique retained handle, consumed exactly once. This cancels
        // asset loads, joins any submitted operation and stops reader read-ahead
        // before the caller can release the backing file or its reservation.
        unsafe { hf2q_video_destroy(self.handle.as_ptr()) }
    }
}

impl<'a> Reader<'a> {
    fn open(
        path: &Path,
        meta: Metadata,
        decode: bool,
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Result<Self, Refusal> {
        if cancelled() {
            return Err(Refusal::Cancelled);
        }
        let bytes = path.as_os_str().as_bytes();
        if bytes.is_empty() || bytes.contains(&0) {
            return Err(Refusal::Invalid);
        }
        // Bound native buffer and timestamp arithmetic even for a mismatched
        // plan. Coded geometry and request-wide caps belong to preflight.
        if meta.count > (usize::MAX - 16) / 2
            || meta.count.checked_mul(meta.duration as usize).is_none()
        {
            return Err(Refusal::Limit);
        }
        let surface_bytes = (meta.width as usize * 4)
            .next_multiple_of(256)
            .checked_mul(meta.height as usize)
            .and_then(|size| size.checked_add(SURFACE_TAIL))
            .ok_or(Refusal::Limit)?;
        let spec = Spec {
            width: meta.width,
            height: meta.height,
            timescale: meta.timescale,
            duration: meta.duration,
            count: meta.count,
            surface_bytes,
        };
        // SAFETY: the complete path slice is valid for this call; CFURL copies
        // it synchronously. Spec is passed by value, with apple.m's C layout.
        let raw = unsafe { hf2q_video_create(bytes.as_ptr(), bytes.len() as isize, spec, decode) };
        let mut reader = Self {
            handle: NonNull::new(raw).ok_or(Refusal::Capacity)?,
            cancelled,
            fps: 0.0,
        };
        reader.wait()?;
        Ok(reader)
    }

    fn check(&self) -> Result<(), Refusal> {
        if (self.cancelled)() {
            Err(Refusal::Cancelled)
        } else {
            Ok(())
        }
    }

    fn wait(&mut self) -> Result<i32, Refusal> {
        loop {
            self.check()?;
            // SAFETY: &mut self serializes operations on this live handle.
            // Check again after each bounded wait, before advancing from
            // asset to track load, starting the reader, or handling a result.
            if !unsafe { hf2q_video_wait(self.handle.as_ptr()) } {
                continue;
            }
            self.check()?;
            // SAFETY: the group has completed. The bridge writes fps only
            // synchronously and never stores the pointer.
            let status = unsafe { hf2q_video_poll(self.handle.as_ptr(), &mut self.fps) };
            match status {
                PENDING => continue,
                READY | SKIP | END => return Ok(status),
                error => return Err(failure(error)),
            }
        }
    }

    /// Asking for index `count` consumes everything remaining through EOF,
    /// including the final completion and count check, without retaining RGB.
    fn advance(&mut self, target: usize) -> Result<bool, Refusal> {
        loop {
            self.check()?;
            // SAFETY: the prior operation has completed and any previous
            // selected image was consumed. No pointer into Rust is submitted.
            unsafe { hf2q_video_read(self.handle.as_ptr(), target) };
            match self.wait()? {
                SKIP => continue,
                status => {
                    self.check()?;
                    return Ok(status == READY);
                }
            }
        }
    }

    fn rgb(&mut self, meta: Metadata) -> Result<RgbImage, Refusal> {
        // Bounded by the checked aligned BGRA allocation in open().
        let len = meta.width as usize * meta.height as usize * 3;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| Refusal::Capacity)?;
        // SAFETY: the destination has len writable bytes. The synchronous
        // bridge checks its exact size and writes every RGB byte on success;
        // it neither reads uninitialized bytes nor retains the pointer.
        unsafe {
            let status = hf2q_video_rgb(self.handle.as_ptr(), bytes.as_mut_ptr(), len);
            if status != READY {
                return Err(failure(status));
            }
            bytes.set_len(len);
        }
        self.check()?;
        RgbImage::from_raw(meta.width, meta.height, bytes).ok_or(Refusal::Invalid)
    }
}

pub(super) fn inspect(
    path: &Path,
    meta: Metadata,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<f32, Refusal> {
    let mut reader = Reader::open(path, meta, false, cancelled)?;
    reader.advance(meta.count)?;
    Ok(reader.fps)
}

pub(super) fn frames<'a>(
    path: &Path,
    meta: Metadata,
    indices: &'a [usize],
    cancelled: &'a (dyn Fn() -> bool + Sync),
) -> Result<impl Iterator<Item = Result<(usize, RgbImage), Refusal>> + 'a, Refusal> {
    if indices.last().is_some_and(|&i| i >= meta.count) || indices.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(Refusal::Invalid);
    }
    let mut reader = Some(Reader::open(path, meta, true, cancelled)?);
    let mut selected = indices.iter().copied();
    Ok(std::iter::from_fn(move || {
        // On error or EOF drop and join immediately, even if the consumer
        // holds onto the iterator. Dropping a partial iterator does the same.
        let mut active = reader.take()?;
        let index = selected.next().unwrap_or(meta.count);
        match active.advance(index) {
            Ok(false) => None,
            Ok(true) => Some(active.rgb(meta).map(|rgb| {
                reader = Some(active);
                (index, rgb)
            })),
            Err(error) => Some(Err(error)),
        }
    }))
}
