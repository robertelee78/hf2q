//! Vision preprocessing (ADR-005 Phase 2c, Task #14).
//!
//! CPU-side image handling for the `/v1/chat/completions` multimodal path
//! (Decision #1 of the 2026-04-23 scope refinement — vision absorbed as
//! Phase 2c sub-phase). Decodes OpenAI-format `image_url` content parts,
//! resizes to the ViT's expected patch grid, and normalizes to a CHW
//! float tensor ready for a future ViT forward pass.
//!
//! # Supported input formats
//!
//!   - `data:image/png;base64,<payload>`  — inline base64, Open WebUI default.
//!   - `data:image/jpeg;base64,<payload>` — same shape, JPEG payload.
//!   - `file:///absolute/path/to/image.{png,jpg,jpeg}` — local file URL.
//!   - `/absolute/path/to/image.{png,jpg,jpeg}` — bare path (shorthand).
//!   - `https://<host>/<path>` — fetched via reqwest blocking client.
//!   - `http://<host>/<path>` — same fetch path as HTTPS.
//!
//! HTTPS URLs are fetched via `reqwest::blocking::Client` with a 10-second
//! timeout and a 20 MB response-body cap. The blocking I/O is wrapped in
//! `tokio::task::block_in_place` so the axum executor thread is not starved
//! while waiting on the network.
//!
//! # Preprocessing pipeline
//!
//!   1. Decode bytes into `image::DynamicImage`.
//!   2. Resize to `target_size × target_size` (typical ViT: 224, 336, 518).
//!   3. Convert to RGB8 (drops alpha channel; mmproj inputs are 3-channel).
//!   4. Normalize each channel: `(pixel/255 - mean[c]) / std[c]`.
//!   5. Transpose HWC → CHW into a flat `Vec<f32>` of length `3 × size × size`.
//!
//! # Not done in this iter (deferred to ViT-forward-pass iter)
//!
//!   - Patchifying `[3, H, W]` → `[N_PATCHES, PATCH_DIM]` via conv stem.
//!     That's a ViT model-side operation, not preprocessing.
//!   - Multi-image batching. A single request may carry multiple images
//!     (OpenAI's `content: [{text}, {image_url}, {image_url}, ...]` shape);
//!     the handler will iterate.

use anyhow::{anyhow, Result};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub(crate) mod beside;
pub mod deepseek41;
pub mod image_token_residual_add;
pub mod mmproj;
pub mod mmproj_weights;
mod pictures;
pub mod pipeline;
pub mod preprocess;
pub mod qwen4;
pub(crate) mod resize_bicubic;
pub mod vit;
pub mod vit_dump;
pub mod vit_gpu;
pub mod vit_gpu_qwen3vl;

/// The largest accepted picture without compression, 8 bits and transparency.
const MAX_ENCODED_IMAGE_BYTES: usize = (4 * preprocess::MAX_DECODED_IMAGE_PIXELS + (1 << 20)) as usize;

#[allow(unused_imports)]
pub(crate) use pictures::PromptPictures;
pub use preprocess::{preprocess_rgb_chw, PreprocessConfig, GEMMA4_VISION_CONFIG};

/// A single preprocessed image ready for the ViT forward pass.
///
/// `pixel_values` carries the CHW-layout f32 tensor produced by
/// `preprocess_rgb_chw` (length = `3 × target_size × target_size`) for
/// the SQUARE-input ClipClassic / Phase-1-Qwen3VL paths. For
/// **variable-resolution** inputs (Qwen3-VL Phase-2 ViT relaxation,
/// ADR-005 iter-225), the optional `(pixel_w, pixel_h)` pair carries
/// the rectangular grid: when `Some(w)` AND `Some(h)`, the tensor
/// length is `3 * h * w`. When both are `None`, the legacy square
/// contract holds and consumers should treat the input as
/// `[3, target_size, target_size]`.
///
/// `source_label` is a debug/log-friendly id (mime type for data URIs,
/// file-name stem for file paths) so request-level tracing can
/// correlate per-image timings without leaking the full URL or payload.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub pixel_values: Vec<f32>,
    /// Square input edge in pixels. For backward compatibility, this is
    /// the trained ViT canvas size (768 for Qwen3-VL, 896 for Gemma4
    /// SigLIP, etc). When `pixel_w`/`pixel_h` are `Some`, this field is
    /// retained for compat but the rectangular fields are authoritative.
    pub target_size: u32,
    /// Rectangular pixel-grid width (Phase-2 variable-resolution).
    /// `None` ⇔ square input at `target_size × target_size`.
    pub pixel_w: Option<u32>,
    /// Rectangular pixel-grid height (Phase-2 variable-resolution).
    /// `None` ⇔ square input at `target_size × target_size`.
    pub pixel_h: Option<u32>,
    pub source_label: String,
}

impl PreprocessedImage {
    /// Resolved pixel-grid `(W, H)` honoring the rectangular fields when
    /// present and falling back to the square `target_size` otherwise.
    /// Consumers downstream of preprocessing should use this in place of
    /// reading `target_size` directly.
    pub fn pixel_grid(&self) -> (u32, u32) {
        let w = self.pixel_w.unwrap_or(self.target_size);
        let h = self.pixel_h.unwrap_or(self.target_size);
        (w, h)
    }
}

// ---------------------------------------------------------------------------
// ImageInput parsing
// ---------------------------------------------------------------------------

/// Parsed image source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageInput {
    /// Base64-encoded image payload. The `mime_type` is the
    /// string between `data:` and `;base64,` — e.g. `"image/png"`.
    DataUri {
        mime_type: String,
        payload_base64: String,
    },
    /// Local filesystem path.
    FilePath(PathBuf),
    /// HTTP(S) URL — fetched at load time with a 10 s timeout and the same size cap.
    HttpUrl(String),
}

/// Parse an OpenAI-format `image_url` string into a typed `ImageInput`.
///
/// Returns `Err` on unrecognized / malformed URLs. The caller should map
/// the error to a 400 invalid_request with `param = "content"`.
pub fn parse_image_url(url: &str) -> Result<ImageInput> {
    // data:image/{fmt};base64,<payload>
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, payload) = rest
            .split_once(",")
            .ok_or_else(|| anyhow!("data URI missing comma separator"))?;
        // Metadata: `image/png;base64` → mime=image/png, encoding=base64.
        let (mime_type, encoding) = meta
            .split_once(";")
            .ok_or_else(|| anyhow!("data URI missing encoding section"))?;
        if encoding != "base64" {
            return Err(anyhow!(
                "data URI encoding '{}' not supported (only 'base64')",
                encoding
            ));
        }
        return Ok(ImageInput::DataUri {
            mime_type: mime_type.to_string(),
            payload_base64: payload.to_string(),
        });
    }

    // file:///path
    if let Some(rest) = url.strip_prefix("file://") {
        // Trim the leading '/' that's always present in file:// URLs to
        // keep an absolute POSIX path.
        let path = if rest.starts_with('/') {
            PathBuf::from(rest)
        } else {
            return Err(anyhow!(
                "file:// URL must contain an absolute path (file:///path)"
            ));
        };
        return Ok(ImageInput::FilePath(path));
    }

    // Bare absolute path.
    if url.starts_with('/') {
        return Ok(ImageInput::FilePath(PathBuf::from(url)));
    }

    // http(s):// — fetched via fetch_https_image.
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(ImageInput::HttpUrl(url.to_string()));
    }

    Err(anyhow!(
        "unrecognized image URL scheme (expected data:, file://, or absolute path)"
    ))
}

/// Stands in for a picture of an earlier message that hf2q cannot read. The
/// request that brings the picture gets the error; without this, every later
/// one of the conversation would, too.
pub(crate) const UNREADABLE_PICTURE: &str = "[This picture could not be read.]";

/// Whether the header of a picture sent as a data URL is of no use. Other URLs
/// are not looked at.
pub(crate) fn unreadable(url: &str) -> bool {
    use base64::Engine;
    let data = url.strip_prefix("data:").and_then(|url| url.split_once(";base64,"));
    let Some((_, payload)) = data else {
        return false;
    };
    let opens = |part: &[u8]| {
        let bytes = base64::engine::general_purpose::STANDARD.decode(part);
        bytes.is_ok_and(|bytes| preprocess::open_image(&bytes).is_ok())
    };
    // The start nearly always holds the header; a phone photo can need more.
    let payload = payload.trim().as_bytes();
    let start = &payload[..payload.len().min(1 << 16)];
    !opens(start) && (start.len() == payload.len() || !opens(payload))
}

/// Read an `ImageInput` into a raw bytes buffer.
pub fn load_image_bytes(input: &ImageInput) -> Result<Vec<u8>> {
    match input {
        ImageInput::DataUri { payload_base64, .. } => {
            use base64::Engine;
            let encoded = payload_base64.trim();
            let max_base64_len = MAX_ENCODED_IMAGE_BYTES.div_ceil(3) * 4;
            if encoded.len() > max_base64_len {
                return Err(anyhow!(
                    "data URI exceeds {}-byte decoded image cap",
                    MAX_ENCODED_IMAGE_BYTES
                ));
            }
            let payload = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|e| anyhow!("base64 decode: {e}"))?;
            if payload.len() > MAX_ENCODED_IMAGE_BYTES {
                return Err(anyhow!(
                    "data URI exceeds {}-byte decoded image cap (got {})",
                    MAX_ENCODED_IMAGE_BYTES,
                    payload.len()
                ));
            }
            Ok(payload)
        }
        ImageInput::FilePath(p) => read_file_bounded(p),
        ImageInput::HttpUrl(url) => fetch_https_image(url),
    }
}

/// Read a file of at most `MAX_ENCODED_IMAGE_BYTES`.
fn read_file_bounded(p: &Path) -> Result<Vec<u8>> {
    const MAX: u64 = MAX_ENCODED_IMAGE_BYTES as u64;
    let meta = std::fs::metadata(p).map_err(|e| anyhow!("stat {}: {e}", p.display()))?;
    if meta.len() > MAX {
        return Err(anyhow!(
            "image file {} exceeds {}-byte cap (got {})",
            p.display(),
            MAX,
            meta.len()
        ));
    }
    std::fs::read(p).map_err(|e| anyhow!("read {}: {e}", p.display()))
}

/// Fetch an HTTPS image URL via reqwest blocking, enforcing:
///   - 10-second total timeout (connect + transfer).
///   - the same size cap as every other picture, checked against Content-Length before download,
///     then enforced again on the byte stream to guard against missing headers.
///
/// The call runs inside `tokio::task::block_in_place` when a tokio runtime
/// is active, so the axum executor thread yields to the blocking pool for the
/// duration of the network I/O instead of stalling it.
fn fetch_https_image(url: &str) -> Result<Vec<u8>> {
    const MAX_BYTES: u64 = MAX_ENCODED_IMAGE_BYTES as u64;

    let fetch = || -> Result<Vec<u8>> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| anyhow!("HTTPS fetch: failed to build client: {e}"))?;

        let resp = client.get(url).send().map_err(|e| {
            if e.is_timeout() {
                anyhow!("HTTPS fetch timed out after 10 s ({})", url)
            } else {
                anyhow!("HTTPS fetch network error ({}): {e}", url)
            }
        })?;

        let status = resp.status();
        if !status.is_success() {
            return Err(anyhow!(
                "HTTPS fetch received HTTP {} from {}",
                status.as_u16(),
                url
            ));
        }

        // Reject oversized payloads early via Content-Length when present.
        if let Some(len) = resp.content_length() {
            if len > MAX_BYTES {
                return Err(anyhow!(
                    "HTTPS fetch: Content-Length {} exceeds {}-byte cap ({})",
                    len,
                    MAX_BYTES,
                    url
                ));
            }
        }

        // Stream body bytes with enforced cap.
        //
        // Security note: we cannot use `resp.bytes()` here because it buffers
        // the entire HTTP body before the size check fires.  A server that
        // omits Content-Length and streams more than MAX_BYTES would force
        // hf2q to allocate the full malicious body in memory before we could
        // reject it (no-Content-Length DoS / OOM vector).
        //
        // reqwest::blocking::Response implements std::io::Read, so we use
        // `Read::take(MAX_BYTES + 1)` which stops pulling bytes from the
        // socket the moment we have read MAX_BYTES + 1 bytes.  If the buffer
        // ends up exactly MAX_BYTES + 1 long the server was over the cap;
        // we return an error WITHOUT reading the rest of the body.  Errors
        // from the underlying read (e.g. network / timeout) surface as
        // std::io::Error which we map to an anyhow context.
        let cap = MAX_BYTES + 1;
        let hint = resp
            .content_length()
            .map(|cl| (cl as usize).min(cap as usize))
            .unwrap_or(0);
        let mut buf: Vec<u8> = Vec::with_capacity(hint);
        resp.take(cap).read_to_end(&mut buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut {
                anyhow!("HTTPS fetch body read timed out ({})", url)
            } else {
                anyhow!("HTTPS fetch body read error ({}): {e}", url)
            }
        })?;

        if buf.len() as u64 >= cap {
            return Err(anyhow!(
                "HTTPS fetch: response body exceeds {}-byte cap ({})",
                MAX_BYTES,
                url
            ));
        }

        Ok(buf)
    };

    // If a tokio runtime is active (axum handler context), use block_in_place
    // so the blocking I/O does not stall the async executor thread.
    // Outside a runtime (unit tests, CLI) call directly.
    match tokio::runtime::Handle::try_current() {
        Ok(_) => tokio::task::block_in_place(fetch),
        Err(_) => fetch(),
    }
}
