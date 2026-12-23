//! ADR-069 V0. Frames of a video in any format macOS can play.
use super::VideoPlan;
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use std::io::Write;

/// A private copy that lives as long as the decoder needs a path.
pub(crate) struct File(tempfile::NamedTempFile);

const PREFIX: &str = "hf2q-video-";

/// Remove copies that a killed server left. A live one is seconds old.
pub(crate) fn sweep() {
    let hour = std::time::Duration::from_secs(3600);
    for entry in std::fs::read_dir(std::env::temp_dir()).into_iter().flatten().flatten() {
        let ours = entry.file_name().to_string_lossy().starts_with(PREFIX);
        let modified = entry.metadata().and_then(|m| m.modified()).ok();
        let age = modified.and_then(|time| time.elapsed().ok());
        if ours && age.is_some_and(|age| age > hour) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

impl File {
    pub(crate) fn new(bytes: &[u8]) -> Result<Self> {
        // MP4 and QuickTime differ in name only, but the system wants a name.
        let mut file = tempfile::Builder::new()
            .prefix(PREFIX)
            .suffix(".mov")
            .tempfile()
            .context("no room for a copy of the video")?;
        file.write_all(bytes)
            .context("no room for a copy of the video")?;
        Ok(Self(file))
    }
}

#[cfg(target_os = "macos")]
mod apple {
    use super::*;
    use std::{ffi::c_void, ffi::CString, os::unix::ffi::OsStrExt};

    #[repr(C)]
    #[derive(Default)]
    struct Video {
        width: u32,
        height: u32,
        duration: f64,
        fps: f64,
    }

    #[link(name = "hf2q_video_reader", kind = "static")]
    #[link(name = "objc")]
    #[link(name = "AVFoundation", kind = "framework")]
    #[link(name = "Foundation", kind = "framework")]
    #[link(name = "CoreMedia", kind = "framework")]
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn hf2q_video_open(path: *const std::ffi::c_char, out: *mut Video) -> bool;
        fn hf2q_video_read(
            path: *const std::ffi::c_char,
            times: *const f64,
            count: usize,
            width: u32,
            height: u32,
            emit: extern "C" fn(*mut c_void, *const u8) -> bool,
            context: *mut c_void,
        ) -> bool;
    }

    struct Sink<'a> {
        size: (u32, u32),
        frame: &'a mut dyn FnMut(RgbImage) -> Result<()>,
        result: Result<()>,
    }

    extern "C" fn emit(context: *mut c_void, pixels: *const u8) -> bool {
        // SAFETY: `read` passes a live Sink and waits for the call; the bridge
        // passes width * height four-byte pixels.
        let (sink, pixels) = unsafe {
            let sink = &mut *context.cast::<Sink<'_>>();
            let (w, h) = sink.size;
            let len = w as usize * h as usize * 4;
            (sink, std::slice::from_raw_parts(pixels, len))
        };
        let mut rgb = Vec::with_capacity(pixels.len() / 4 * 3);
        for p in pixels.chunks_exact(4) {
            rgb.extend_from_slice(&p[..3]);
        }
        let image = RgbImage::from_raw(sink.size.0, sink.size.1, rgb);
        sink.result = image.context("bad frame").and_then(|i| (sink.frame)(i));
        sink.result.is_ok()
    }

    impl File {
        fn path(&self) -> Result<CString> {
            Ok(CString::new(self.0.path().as_os_str().as_bytes())?)
        }

        pub(crate) fn plan(&self, most: usize) -> Result<VideoPlan> {
            let mut v = Video::default();
            let path = self.path()?;
            // SAFETY: both pointers are valid for this synchronous call.
            ensure!(
                unsafe { hf2q_video_open(path.as_ptr(), &mut v) },
                "macOS cannot play this video; send an MP4 or QuickTime file with H.264 or HEVC"
            );
            VideoPlan::new((v.width, v.height), v.duration, v.fps, most)
        }

        pub(crate) fn read(
            &self,
            size: (u32, u32),
            times: &[f64],
            frame: &mut dyn FnMut(RgbImage) -> Result<()>,
        ) -> Result<()> {
            let path = self.path()?;
            let mut sink = Sink {
                size,
                frame,
                result: Ok(()),
            };
            // SAFETY: every pointer outlives this synchronous call.
            let done = unsafe {
                hf2q_video_read(
                    path.as_ptr(),
                    times.as_ptr(),
                    times.len(),
                    size.0,
                    size.1,
                    emit,
                    (&raw mut sink).cast(),
                )
            };
            sink.result?;
            ensure!(done, "the video is damaged: a frame cannot be decoded");
            Ok(())
        }
    }
}

#[cfg(not(target_os = "macos"))]
impl File {
    pub(crate) fn plan(&self, _: usize) -> Result<VideoPlan> {
        anyhow::bail!("video needs macOS")
    }
    pub(crate) fn read(
        &self,
        _: (u32, u32),
        _: &[f64],
        _: &mut dyn FnMut(RgbImage) -> Result<()>,
    ) -> Result<()> {
        anyhow::bail!("video needs macOS")
    }
}
