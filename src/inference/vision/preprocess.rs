//! CHW float-tensor preprocessing for ViT-family vision encoders.
//!
//! Decodes image bytes, resizes to `target_size × target_size`, converts
//! to RGB8, normalizes each channel with the supplied mean/std, and
//! transposes HWC → CHW into a flat `Vec<f32>` of length `3 × size × size`.
//!
//! Matches the standard HF `AutoImageProcessor` behavior for ViT-class
//! models; the only deliberate simplification is we always rescale to the
//! exact `target_size` (no "crop-to-aspect" mode — a later iter can add
//! that when a model needs it).
//!
//! # Normalization constants
//!
//! - `GEMMA4_VISION_CONFIG` — ImageNet mean/std, 896×896 input
//!   (Gemma 4 MoE vision tower default — fixed-resolution SigLIP-49 path).
//! - Other per-model configs land alongside their forward-pass code
//!   (e.g. `NOMIC_VISION_CONFIG` when a Nomic vision encoder ports).
//!
//! # Gemma4V (Gemma 4.6 / Qwen-3.6 era hybrid) preprocessing
//!
//! `preprocess_gemma4v` is a SIBLING entry point — separate from the
//! fixed-resolution `preprocess_rgb_chw` path. It implements the
//! variable-resolution patchifier the peer uses for its gemma4v
//! projector type:
//!
//!   1. Patchify image at native resolution into `patch_size × patch_size`
//!      tiles. Compute `(n_x, n_y)` such that `n_x * n_y` lies in
//!      `[token_min, token_max]` (typically `[252, 280]`); downscale
//!      preserving aspect ratio when the native grid exceeds the cap.
//!   2. Each pixel is mapped `[0, 1] → [-3, +1]` via `4x − 3`. This is
//!      the algebraic collapse of the peer's two-step scale-bias chain:
//!      u8→f32 conversion with mean=std=[0.5, 0.5, 0.5] yields `2x − 1`,
//!      and a `(2.0, -1.0)` scale-bias then
//!      applies `2y − 1` on top of that, composing to
//!      `4x − 3`. The SigLIP-49 fixed-res path's `GEMMA4_VISION_CONFIG`
//!      stops at the `2x − 1` step (no scale-bias follow-up) and is
//!      therefore NOT byte-identical to the gemma4v variable-res path
//!      — they target different model graphs (ADR-005 Phase 2c iter-125,
//!      W56).
//!   3. Returns a `[N_patches, patch_size² × 3]` flat patch buffer plus
//!      per-patch `pos_x` and `pos_y` index arrays so the dual
//!      position-embed lookup
//!      and the per-axis 2D RoPE step can reuse them
//!      downstream without re-deriving the (px, py) → (pos_x, pos_y)
//!      mapping.
//!
//! The existing `preprocess_rgb_chw` is unchanged.
//!
//! # ADR-005 Phase 2c iter-121 (W52) — peer-parity resize
//!
//! Earlier iters used `image::imageops::FilterType::Triangle` for the
//! gemma4v resize step. That's a separable triangle filter with
//! pixel-center sampling and round-to-nearest output — which does NOT
//! match the peer's dynamic-size preprocessor. The
//! peer's algorithm is corner-aligned bilinear interpolation followed
//! by truncation-to-uint8. For sparse-signal fixtures
//! (e.g. four corner dots on white), the difference between
//! corner-aligned + truncation and center-aligned + round-to-nearest
//! is large enough to flip patch-level pixel values and produce a
//! qualitatively different ViT input — exactly what was observed in
//! iter-117 through iter-120 (hf2q text "image-blind" vs llama-mtmd-cli
//! "square frame made of four"). This iter ports the byte-faithful
//! algorithm into hf2q so the variable-resolution patch tensor matches
//! `llama-mtmd-cli`'s for the same input bytes.

use anyhow::{anyhow, Result};
use image::{
    imageops::FilterType, metadata::Orientation, ImageBuffer, ImageDecoder, ImageFormat, Rgb,
    RgbImage,
};
use std::io::Cursor;

/// A 48-megapixel photo passes. Larger pictures are refused by their header,
/// before a small hostile file can ask for gigabytes. Every family then scales
/// the picture down to its own size.
pub(crate) const MAX_DECODED_IMAGE_PIXELS: u64 = 48 << 20;

/// Longest side a JPEG can have. A longer strip would not get smaller when a
/// family scales it down, because its short side has a minimum.
const MAX_SIDE: u32 = 65_535;

fn validate_decoded_image_extent(width: u32, height: u32) -> Result<()> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| anyhow!("decoded image dimensions overflow: {width}x{height}"))?;
    if pixels == 0 || pixels > MAX_DECODED_IMAGE_PIXELS || width.max(height) > MAX_SIDE {
        return Err(anyhow!(
            "decoded image dimensions {width}x{height} exceed {} pixels or {MAX_SIDE} pixels on one side",
            MAX_DECODED_IMAGE_PIXELS
        ));
    }
    Ok(())
}

/// The decoder of a picture of an accepted size, and how to turn its pixels
/// upright: phones store the turn beside them.
pub(crate) fn open_image(
    bytes: &[u8],
) -> Result<(impl image::ImageDecoder + '_, Orientation)> {
    // The content decides, not the type that the client names. omp sends WebP.
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| anyhow!("inspect image header: {error}"))?;
    if !matches!(
        reader.format(),
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif)
    ) {
        return Err(anyhow!("send a PNG, JPEG, WebP or GIF picture"));
    }
    let mut decoder = reader
        .into_decoder()
        .map_err(|error| anyhow!("inspect image dimensions: {error}"))?;
    let (width, height) = decoder.dimensions();
    validate_decoded_image_extent(width, height)?;
    // A picture with a broken note about its turn is still a picture.
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    Ok((decoder, orientation))
}

/// Size of the upright picture, from the header.
pub(crate) fn validate_decode_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let (decoder, orientation) = open_image(bytes)?;
    let (width, height) = decoder.dimensions();
    Ok(match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (height, width),
        _ => (width, height),
    })
}

/// Decode a picture, of an animation the first frame, and turn it upright.
/// Transparency is put on white, as the Hugging Face processors of these
/// models do; dropping it can hide dark text.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<RgbImage> {
    let (decoder, orientation) = open_image(bytes)?;
    let mut image =
        image::DynamicImage::from_decoder(decoder).map_err(|e| anyhow!("decode image: {e}"))?;
    image.apply_orientation(orientation);
    if !image.color().has_alpha() {
        return Ok(image.into_rgb8());
    }
    let image = image.into_rgba8();
    let mut rgb = RgbImage::new(image.width(), image.height());
    for (to, from) in rgb.pixels_mut().zip(image.pixels()) {
        let alpha = u32::from(from[3]);
        for channel in 0..3 {
            let mixed = u32::from(from[channel]) * alpha + 255 * (255 - alpha);
            to[channel] = ((mixed + 127) / 255) as u8;
        }
    }
    Ok(rgb)
}

/// Preprocessing knobs for a specific ViT model family.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessConfig {
    /// Square input side length the ViT expects (e.g. 224, 336, 518, 896).
    pub target_size: u32,
    /// Per-channel mean in `[R, G, B]` order, in [0, 1] pixel-normalized
    /// scale. Typical ImageNet: `[0.485, 0.456, 0.406]`.
    pub mean: [f32; 3],
    /// Per-channel std in `[R, G, B]` order, in [0, 1] scale. ImageNet:
    /// `[0.229, 0.224, 0.225]`.
    pub std: [f32; 3],
}

/// Gemma 4 MoE vision tower preprocessing. Verified against the HF
/// `Gemma3ImageProcessor` defaults for the 26B MoE variant.
pub const GEMMA4_VISION_CONFIG: PreprocessConfig = PreprocessConfig {
    target_size: 896,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
};

/// Decode image bytes and preprocess to a CHW float tensor.
///
/// Returns `Vec<f32>` of length `3 * config.target_size * config.target_size`,
/// layout `[C=3, H=size, W=size]` (row-major within each channel; channels
/// concatenated). Caller reshapes as needed for the ViT's patch stem.
///
/// # Errors
///
/// - Unrecognized image format (not PNG, JPEG, WebP or GIF).
/// - Decoding fails (truncated / corrupt).
/// - `target_size == 0` or exceeds `u16::MAX` (defensive).
pub fn preprocess_rgb_chw(bytes: &[u8], config: &PreprocessConfig) -> Result<Vec<f32>> {
    if config.target_size == 0 || config.target_size > u16::MAX as u32 {
        return Err(anyhow!(
            "invalid target_size {}: must be in 1..=65535",
            config.target_size
        ));
    }

    let img = image::DynamicImage::ImageRgb8(decode_rgb(bytes)?);

    // Resize to target × target. `FilterType::Triangle` = bilinear;
    // matches HF's default `Image.BILINEAR` resize mode.
    let resized = img.resize_exact(config.target_size, config.target_size, FilterType::Triangle);
    let rgb = resized.into_rgb8();
    let size = config.target_size as usize;
    let hw = size * size;

    // HWC → CHW + per-channel normalize.
    let mut out = vec![0f32; 3 * hw];
    for (y, row) in rgb.rows().enumerate() {
        for (x, pix) in row.enumerate() {
            let channels = [
                pix[0] as f32 / 255.0,
                pix[1] as f32 / 255.0,
                pix[2] as f32 / 255.0,
            ];
            let idx = y * size + x;
            for (c, &channel) in channels.iter().enumerate() {
                out[c * hw + idx] = (channel - config.mean[c]) / config.std[c];
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Gemma4V variable-resolution preprocessing
// ---------------------------------------------------------------------------

/// Knobs for the gemma4v patchifier. Defaults to the peer's
/// gemma4v projector settings:
///   - `patch_size = 16`
///   - `n_merge = 3` (pool kernel size; pre-pool patch grid axes must
///     be multiples of `n_merge` so the n_merge×n_merge avg-pool
///     produces an exact integer post-pool grid)
///   - `token_min = 252`, `token_max = 280` — **post-pool** token
///     bounds. The peer's token-limit
///     helper converts these to
///     pixel bounds:
///       `image_min_pixels = 252 * patch_size² * n_merge² = 580608`
///       `image_max_pixels = 280 * patch_size² * n_merge² = 645120`.
///     These pixel bounds are what the ratio-preserving size
///     computation actually
///     consumes when picking the resized image dims; the resulting
///     pre-pool patch grid `(n_x, n_y)` is therefore aligned to
///     `align_size = patch_size * n_merge = 48` pixels — i.e. each
///     axis is automatically a multiple of `n_merge`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4vPreprocessConfig {
    /// Patch edge length (square; pixel count per patch is `patch_size²`).
    pub patch_size: u32,
    /// Pool kernel size (n_merge × n_merge avg-pool after the ViT).
    /// Pre-pool patch grid axes are constrained to be multiples of this.
    pub n_merge: u32,
    /// Lower bound on the **post-pool** token count, i.e.
    /// `(n_x / n_merge) * (n_y / n_merge)` (inclusive). Small images
    /// are upscaled to meet this floor — the peer does the same
    /// (small inputs degrade quality without it).
    pub token_min: u32,
    /// Upper bound on the **post-pool** token count (inclusive). Large
    /// images are downscaled (preserving aspect ratio) until the
    /// post-pool grid fits.
    pub token_max: u32,
    /// Per-channel normalization from the projector's
    /// `clip.vision.image_mean` / `clip.vision.image_std`. Pixels are mapped
    /// `x ∈ [0, 1] → 2·((x − mean)/std) − 1`, the reference's normalize step
    /// followed by the gemma4v graph's `(2, −1)` scale-bias. hf2q's converter
    /// writes mean 0 / std 1 (→ `2x − 1`, range [−1, +1]); an older projector
    /// carrying mean = std = 0.5 yields the historical `4x − 3`.
    pub mean: [f32; 3],
    /// See [`Gemma4vPreprocessConfig::mean`].
    pub std: [f32; 3],
}

impl Gemma4vPreprocessConfig {
    /// Use the normalization recorded in the loaded projector.
    pub fn with_normalization(mut self, mean: [f32; 3], std: [f32; 3]) -> Self {
        self.mean = mean;
        self.std = std;
        self
    }
}

/// Default gemma4v config — locked to the peer's reference values so
/// the hf2q output matches the GGUF tower's expected token budget.
pub const GEMMA4V_PREPROCESS_DEFAULT: Gemma4vPreprocessConfig = Gemma4vPreprocessConfig {
    patch_size: 16,
    n_merge: 3,
    token_min: 252,
    token_max: 280,
    mean: [0.0, 0.0, 0.0],
    std: [1.0, 1.0, 1.0],
};

/// Output of `preprocess_gemma4v` — a variable-resolution patch tensor
/// plus the per-patch `(pos_x, pos_y)` index arrays the dual position
/// embedding and 2D RoPE both consume.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4vPreprocessed {
    /// Flat `[N_patches, 3 × patch_size²]` tensor in row-major order.
    /// Within each row, the `3 × patch_size²` inner dim iterates as
    /// `(c, dy, dx)` — channel-major, pixel-minor — matching the
    /// CHW im2col layout the peer's conv-2d produces over
    /// `inp_raw[ne0=W, ne1=H, ne2=C]`
    /// (`iic*(KH*KW) + ikh*KW + ikw` flat indexing).
    /// The GGUF-stored `v.patch_embd.weight` is CHW per output row
    /// (writer applies `permute(0, 3, 1, 2)`); the linear matmul `out[n][o]
    /// = Σ_k weight[o][k] · patches[n][k]` requires both sides to share
    /// the same `(c, dy, dx)` flat indexing for `k` to refer to the
    /// same spatial-channel position. ADR-005 Phase 2c iter-126 (W57)
    /// fixed the prior HWC `(dy, dx, c)` ordering — that ordering
    /// matched candle's HWC reshape but candle reads HF source weight
    /// directly without the CHW permute, so HWC↔HWC worked there. Hf2q
    /// reads the CHW-permuted GGUF weight, so it requires CHW patches.
    pub patches: Vec<f32>,
    /// Per-patch X-axis position index, length `N_patches`. Patch
    /// `(px, py)` (column, row) at the post-resize grid maps to
    /// `pos_x[py*n_x + px] = px`.
    pub pos_x: Vec<u32>,
    /// Per-patch Y-axis position index, length `N_patches`. Patch
    /// `(px, py)` maps to `pos_y[py*n_x + px] = py`.
    pub pos_y: Vec<u32>,
    /// Patches along the X (column) axis after resizing.
    pub n_x: u32,
    /// Patches along the Y (row) axis after resizing.
    pub n_y: u32,
}

impl Gemma4vPreprocessed {
    /// `n_x * n_y` — convenience for callers that only need the total.
    pub fn n_patches(&self) -> u32 {
        self.n_x.saturating_mul(self.n_y)
    }
}

/// Decode + variable-resolution patchify for the gemma4v vision tower.
///
/// Implements the peer's gemma4v graph input contract:
///
///   - Decode image bytes (PNG/JPEG only, same restriction as
///     `preprocess_rgb_chw`).
///   - Compute the largest aspect-ratio-preserving size `(W, H)` such
///     that `(W/patch) * (H/patch) ≤ token_max`. If the resulting
///     patch count would fall below `token_min`, scale up to the
///     smallest size that meets the floor. `W` and `H` are rounded
///     down to multiples of `patch_size` so patchification is exact.
///   - Resize via bilinear (the peer's resize algorithm for the
///     gemma4v projector).
///   - Patchify into `[N_patches, patch_size² × 3]` with pixel layout
///     `(dy, dx, c)` per patch (matches candle's reshape, see
///     `Gemma4vPreprocessed::patches` doc).
///   - Pixel-scale `4x − 3` so the per-patch values are in `[-3, +1]`.
///     This is the algebraic collapse of the peer's two-step chain:
///     u8→f32 conversion with mean=std=[0.5,0.5,0.5]
///     gives `2x − 1` (range `[-1, +1]`), and a
///     `(2.0, -1.0)` scale-bias then applies `2y − 1` on top, yielding
///     `4x − 3`. Folded here into a single CPU pass so the GPU patch-embd
///     conv sees byte-faithful inputs (ADR-005 Phase 2c iter-125, W56).
///
/// # Errors
///
/// - `cfg.patch_size == 0` or `cfg.token_max == 0` (defensive).
/// - `cfg.token_min > cfg.token_max` (caller bug).
/// - Image format not PNG/JPEG.
/// - Image dimension `< patch_size` after sniff (cannot patchify a
///   single-pixel image into ≥1 patch of `patch_size² × 3` pixels).
pub fn preprocess_gemma4v(
    bytes: &[u8],
    cfg: &Gemma4vPreprocessConfig,
) -> Result<Gemma4vPreprocessed> {
    if cfg.patch_size == 0 {
        return Err(anyhow!("gemma4v: patch_size must be > 0"));
    }
    if cfg.n_merge == 0 {
        return Err(anyhow!("gemma4v: n_merge must be > 0"));
    }
    if cfg
        .std
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
        || cfg.mean.iter().any(|value| !value.is_finite())
    {
        return Err(anyhow!(
            "gemma4v: projector image_mean/image_std must be finite with std > 0 (got mean {:?}, std {:?})",
            cfg.mean,
            cfg.std
        ));
    }
    if cfg.token_max == 0 {
        return Err(anyhow!("gemma4v: token_max must be > 0"));
    }
    if cfg.token_min > cfg.token_max {
        return Err(anyhow!(
            "gemma4v: token_min ({}) > token_max ({})",
            cfg.token_min,
            cfg.token_max
        ));
    }

    let src_rgb = decode_rgb(bytes)?;
    let (orig_w, orig_h) = src_rgb.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err(anyhow!("gemma4v: image has zero dimension"));
    }

    let p = cfg.patch_size;
    let (n_x, n_y) =
        compute_gemma4v_patch_grid(orig_w, orig_h, p, cfg.n_merge, cfg.token_min, cfg.token_max)?;
    let target_w = n_x * p;
    let target_h = n_y * p;

    // ADR-005 Phase 2c iter-121 (W52): byte-faithful match against
    // `llama-mtmd-cli`'s dynamic-size preprocessor. The peer's
    // resize runs with padding enabled
    // (the default — gemma4v's projector init
    // does not override it), so we replicate the
    // padded-resize branch with a black pad color ({0,0,0}).
    // Bilinear sampling is corner-aligned
    // with truncation-to-uint8, NOT the image crate's
    // `FilterType::Triangle` (center-aligned, round-to-nearest).
    let rgb = resize_bilinear_pad_peer(&src_rgb, target_w, target_h, [0, 0, 0]);

    let n_patches = (n_x as usize) * (n_y as usize);
    let p_us = p as usize;
    let inner = p_us * p_us * 3;
    let mut patches = vec![0f32; n_patches * inner];
    let mut pos_x = Vec::with_capacity(n_patches);
    let mut pos_y = Vec::with_capacity(n_patches);

    // Patchify in (py, px, c, dy, dx) order — channel-major within
    // each patch row to match the CHW im2col layout consumed by
    // the peer's patch_embd conv (see `Gemma4vPreprocessed::patches`
    // doc) and the CHW-permuted GGUF weight (`gguf.rs:995`).
    // ADR-005 Phase 2c iter-126
    // (W57): prior HWC `(dy, dx, c)` ordering was a mismatch against
    // the GGUF weight's CHW per-output-row layout — uniform-channel
    // patches still produced byte-identical output (Σ over channels
    // collapses), but every non-grayscale patch diverged from peer
    // (parity probe stage 01 max_abs=64.6 with correlation 0.967 even
    // after iter-125's `4x − 3` fix). This fix is the index permutation
    // patches[(c, dy, dx)] = (pix(dy, dx)[c]/255)*4 - 3.
    let p2 = p_us * p_us; // patch_size² (pixels per channel-plane in one patch)
    for py in 0..n_y {
        for px in 0..n_x {
            let patch_idx = (py as usize) * (n_x as usize) + (px as usize);
            let row_base = patch_idx * inner;
            pos_x.push(px);
            pos_y.push(py);
            for dy in 0..p {
                for dx in 0..p {
                    let img_x = px * p + dx;
                    let img_y = py * p + dy;
                    let pix = rgb.get_pixel(img_x, img_y);
                    let pos_in_plane = (dy as usize) * p_us + (dx as usize);
                    // ADR-005 Phase 2c iter-125 (W56): byte-faithful match
                    // against the peer's two-step scale-bias chain.
                    // Step 1 — u8→f32 conversion with
                    // mean=std=[0.5,0.5,0.5]:
                    //     y = (pix/255 - 0.5)/0.5  = 2*pix/255 - 1   ∈ [-1, +1]
                    // Step 2 — a `(2.0, -1.0)` scale-bias:
                    //     z = 2*y + (-1)           = 2*(2*pix/255 - 1) - 1
                    //                              = 4*pix/255 - 3    ∈ [-3, +1]
                    // Folded into a single CPU expression: `4x − 3`. Iter-124
                    // parity probe (W55, 625f94a) showed hf2q was one full
                    // `2x − 1` step short, producing the algebraic identity
                    // hf2q = (peer + 1) / 2; i.e. peer = 2*hf2q + 1.
                    //
                    // `0 * p2` is intentional symmetry with the `1 * p2` /
                    // `2 * p2` lines below — visually parallel CHW layout
                    // makes the channel-stride pattern obvious. Clippy's
                    // `erasing_op` is a false positive here.
                    #[allow(clippy::erasing_op, clippy::identity_op)]
                    {
                        patches[row_base + 0 * p2 + pos_in_plane] =
                            2.0 * ((pix[0] as f32 / 255.0 - cfg.mean[0]) / cfg.std[0]) - 1.0;
                        patches[row_base + 1 * p2 + pos_in_plane] =
                            2.0 * ((pix[1] as f32 / 255.0 - cfg.mean[1]) / cfg.std[1]) - 1.0;
                        patches[row_base + 2 * p2 + pos_in_plane] =
                            2.0 * ((pix[2] as f32 / 255.0 - cfg.mean[2]) / cfg.std[2]) - 1.0;
                    }
                }
            }
        }
    }

    Ok(Gemma4vPreprocessed {
        patches,
        pos_x,
        pos_y,
        n_x,
        n_y,
    })
}

/// Compute `(n_x, n_y)` — the pre-pool patch grid — for a
/// `(orig_w, orig_h)` image given a patch edge `p`, pool kernel size
/// `n_merge`, and `[token_min, token_max]` **post-pool** token bounds.
///
/// This must stay byte-faithful to the peer's ratio-preserving size
/// computation for the gemma4v projector. The pixel bounds come from
/// the post-pool token bounds via
///   `image_min_pixels = token_min * patch_size² * n_merge²`
///   `image_max_pixels = token_max * patch_size² * n_merge²`.
///
/// Algorithm (this is "smart_resize" from the HF transformers code):
///   - `align_size = p * n_merge` (= 48 for gemma4v defaults).
///   - "Always align up first": `h_bar = max(align, round_by(h))`,
///     `w_bar = max(align, round_by(w))`, where `round_by(x)` =
///     `round(x/align)*align`.
///   - If `h_bar*w_bar > max_pixels`: `beta = sqrt(h*w / max_pixels)`;
///     `h_bar = max(align, floor_by(h/beta))`,
///     `w_bar = max(align, floor_by(w/beta))`.
///   - Else if `h_bar*w_bar < min_pixels`:
///     `beta = sqrt(min_pixels / (h*w))`;
///     `h_bar = ceil_by(h*beta)`, `w_bar = ceil_by(w*beta)`.
///
/// Returned `(n_x, n_y) = (w_bar/p, h_bar/p)` — both are multiples of
/// `n_merge` by construction, matching the gemma4v pool kernel's
/// invariant. Post-pool token count = `(n_x/n_merge) * (n_y/n_merge)`.
fn compute_gemma4v_patch_grid(
    orig_w: u32,
    orig_h: u32,
    p: u32,
    n_merge: u32,
    token_min: u32,
    token_max: u32,
) -> Result<(u32, u32)> {
    let align_size: u64 = (p as u64) * (n_merge as u64);
    if align_size == 0 {
        return Err(anyhow!(
            "gemma4v patch grid: align_size = patch_size ({p}) * n_merge ({n_merge}) is zero"
        ));
    }
    // Pixel-area bounds: patch_area = p² * n_merge².
    let patch_area: u64 = (p as u64) * (p as u64) * (n_merge as u64) * (n_merge as u64);
    let min_pixels: u64 = (token_min as u64) * patch_area;
    let max_pixels: u64 = (token_max as u64) * patch_area;

    // Helpers: round / ceil / floor `x` to a multiple of `align_size`.
    let round_by =
        |x: f64| -> u64 { ((x / align_size as f64).round() as i64).max(0) as u64 * align_size };
    let ceil_by =
        |x: f64| -> u64 { ((x / align_size as f64).ceil() as i64).max(0) as u64 * align_size };
    let floor_by =
        |x: f64| -> u64 { ((x / align_size as f64).floor() as i64).max(0) as u64 * align_size };

    let width = orig_w as u64;
    let height = orig_h as u64;

    // "Always align up first".
    let mut h_bar: u64 = align_size.max(round_by(height as f64));
    let mut w_bar: u64 = align_size.max(round_by(width as f64));

    if h_bar * w_bar > max_pixels {
        // Shrink toward max_pixels.
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = align_size.max(floor_by(height as f64 / beta));
        w_bar = align_size.max(floor_by(width as f64 / beta));
    } else if h_bar * w_bar < min_pixels {
        // Grow toward min_pixels.
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ceil_by(height as f64 * beta);
        w_bar = ceil_by(width as f64 * beta);
    }

    let n_x_u64 = w_bar / (p as u64);
    let n_y_u64 = h_bar / (p as u64);
    if n_x_u64 == 0 || n_y_u64 == 0 || n_x_u64 > u32::MAX as u64 || n_y_u64 > u32::MAX as u64 {
        return Err(anyhow!(
            "gemma4v patch grid: degenerate output ({} x {}) for input ({} x {})",
            n_x_u64,
            n_y_u64,
            orig_w,
            orig_h
        ));
    }
    let n_x = n_x_u64 as u32;
    let n_y = n_y_u64 as u32;

    // Defensive: post-condition. Both axes must be multiples of n_merge
    // (the gemma4v pool kernel invariant). With align_size = p*n_merge
    // and `_bar` computed via *_by_factor on align_size, this is
    // guaranteed mathematically; assert for paranoia.
    debug_assert!(
        n_x % n_merge == 0 && n_y % n_merge == 0,
        "gemma4v patch grid: ({n_x},{n_y}) not aligned to n_merge={n_merge}"
    );

    Ok((n_x, n_y))
}

// ---------------------------------------------------------------------------
// Byte-faithful peer bilinear resize (ADR-005 Phase 2c iter-121, W52)
// ---------------------------------------------------------------------------

/// Corner-aligned bilinear resize matching the peer's bilinear resize
/// byte-for-byte.
///
/// Differences vs `image::imageops::FilterType::Triangle`:
///   - **Sampling alignment**: uses `x_ratio = (src_w-1)/(target_w-1)`
///     (vertex/corner-aligned — corners coincide), NOT center-aligned
///     `(src_w/target_w)` with half-pixel offsets.
///   - **Bounds clamping**: when integer truncation puts `x0` at the last
///     column, `x1 = min(x0+1, src_w-1)` clamps to the last column, so
///     edge pixels are weighted-blended with themselves (degenerate lerp).
///   - **No antialiasing**: even when downscaling, no kernel widening —
///     this is a 2×2 nearest-neighbor lerp regardless of scale ratio.
///   - **u8 cast**: `static_cast<uint8_t>(lerp(top, bottom, yf))` — C++
///     truncation-toward-zero of a non-negative float is `floor`, NOT
///     round-to-nearest.
fn resize_bilinear_peer(src: &RgbImage, target_w: u32, target_h: u32) -> RgbImage {
    let src_w = src.width();
    let src_h = src.height();
    if target_w == 0 || target_h == 0 || src_w == 0 || src_h == 0 {
        return ImageBuffer::new(target_w.max(1), target_h.max(1));
    }
    if src_w == target_w && src_h == target_h {
        return src.clone();
    }

    // Match `mtmd-image.cpp:209-210` exactly (vertex-aligned ratio).
    let x_ratio = if target_w > 1 {
        (src_w as f32 - 1.0) / (target_w as f32 - 1.0)
    } else {
        0.0
    };
    let y_ratio = if target_h > 1 {
        (src_h as f32 - 1.0) / (target_h as f32 - 1.0)
    } else {
        0.0
    };

    let mut dst: RgbImage = ImageBuffer::new(target_w, target_h);
    let src_w_i = src_w as i32;
    let src_h_i = src_h as i32;

    for y in 0..target_h {
        for x in 0..target_w {
            let px = x as f32 * x_ratio;
            let py = y as f32 * y_ratio;

            // `std::min(static_cast<int>(px), src.nx - 1)` —
            // C++ int-cast of non-negative float is truncation = floor.
            let x0 = (px as i32).min(src_w_i - 1).max(0);
            let y0 = (py as i32).min(src_h_i - 1).max(0);
            let x1 = (x0 + 1).min(src_w_i - 1);
            let y1 = (y0 + 1).min(src_h_i - 1);

            let xf = px - (x0 as f32);
            let yf = py - (y0 as f32);

            let p00 = src.get_pixel(x0 as u32, y0 as u32).0;
            let p10 = src.get_pixel(x1 as u32, y0 as u32).0;
            let p01 = src.get_pixel(x0 as u32, y1 as u32).0;
            let p11 = src.get_pixel(x1 as u32, y1 as u32).0;

            let mut out = [0u8; 3];
            for c in 0..3 {
                // lerp(s, e, t) = s + (e - s) * t  (mtmd-image.cpp:558-560)
                let top = (p00[c] as f32) + ((p10[c] as f32) - (p00[c] as f32)) * xf;
                let bottom = (p01[c] as f32) + ((p11[c] as f32) - (p01[c] as f32)) * xf;
                let v = top + (bottom - top) * yf;
                // C++ `static_cast<uint8_t>(positive_float)` = truncation = floor.
                // Clamp to [0, 255] for paranoia (lerp of u8s in [0, 255]
                // with t ∈ [0, 1] is already in-range, but defensive).
                out[c] = v.clamp(0.0, 255.0) as u8;
            }
            dst.put_pixel(x, y, Rgb(out));
        }
    }
    dst
}

/// Resize-with-padding match for the peer's padded resize.
///
///   - Compute `scale = min(target_w/src.nx, target_h/src.ny)` —
///     fit-inside, aspect-ratio preserving.
///   - `new_w = min(ceil(src.nx * scale), target_w)`,
///     `new_h = min(ceil(src.ny * scale), target_h)`.
///   - Bilinear-resize to `(new_w, new_h)` via
///     `resize_bilinear_peer`.
///   - Allocate `target_w × target_h` filled with `pad_color`, composite
///     resized image at `((target_w - new_w)/2, (target_h - new_h)/2)`
///     (center).
///
/// For square inputs where target is square (the common gemma4v case
/// after the ratio-preserving size computation), `new_w == target_w` and
/// `new_h == target_h`, so the padding is a no-op and behavior reduces
/// to plain bilinear. For non-square inputs the center-pad is what
/// the peer emits, and we match it.
fn resize_bilinear_pad_peer(
    src: &RgbImage,
    target_w: u32,
    target_h: u32,
    pad_color: [u8; 3],
) -> RgbImage {
    let src_w = src.width();
    let src_h = src.height();
    if src_w == target_w && src_h == target_h {
        return src.clone();
    }
    if target_w == 0 || target_h == 0 || src_w == 0 || src_h == 0 {
        return ImageBuffer::new(target_w.max(1), target_h.max(1));
    }

    let scale_w = (target_w as f32) / (src_w as f32);
    let scale_h = (target_h as f32) / (src_h as f32);
    let scale = scale_w.min(scale_h);

    let new_w_f = (src_w as f32) * scale;
    let new_h_f = (src_h as f32) * scale;
    // `std::ceil` then min-clamp to target.
    let new_w = (new_w_f.ceil() as i64).min(target_w as i64).max(1) as u32;
    let new_h = (new_h_f.ceil() as i64).min(target_h as i64).max(1) as u32;

    let resized = resize_bilinear_peer(src, new_w, new_h);

    // Fill dst with pad_color.
    let mut dst: RgbImage = ImageBuffer::from_pixel(target_w, target_h, Rgb(pad_color));

    // Composite at center.
    let offset_x = ((target_w - new_w) / 2) as i32;
    let offset_y = ((target_h - new_h) / 2) as i32;
    for y in 0..new_h {
        for x in 0..new_w {
            let dx = (x as i32) + offset_x;
            let dy = (y as i32) + offset_y;
            if dx < 0 || dy < 0 || dx >= target_w as i32 || dy >= target_h as i32 {
                continue;
            }
            let p = *resized.get_pixel(x, y);
            dst.put_pixel(dx as u32, dy as u32, p);
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Qwen3-VL variable-resolution preprocessing (ADR-005 iter-224 Wedge-4d)
// ---------------------------------------------------------------------------

/// Knobs for the Qwen3-VL "smart_resize" preprocessor, sourced from
/// the peer's projector init and token-limit helper.
///
/// For Qwen3-VL the per-token budget defaults to `[8, 4096]`. The
/// pixel-area bounds are derived as
/// `image_min_pixels = 8 * patch_size² * spatial_merge_size²`,
/// `image_max_pixels = 4096 * patch_size² * spatial_merge_size²`. With
/// `patch_size=16` and `spatial_merge_size=2` (Qwen3-VL canonical):
///   - `image_min_pixels = 8 * 1024 = 8192`
///   - `image_max_pixels = 4096 * 1024 = 4_194_304`
///
/// `align_size = patch_size * spatial_merge_size` (= 32 for canonical
/// Qwen3-VL). Both output axes are multiples of `align_size`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlPreprocessConfig {
    /// ViT patch edge length (Qwen3-VL: 16). Sourced from
    /// `MmprojConfig.patch_size`.
    pub patch_size: u32,
    /// Spatial-merge degree (Qwen3-VL: 2 → 2×2 merge, 4× token
    /// reduction). Sourced from
    /// `MmprojConfig.spatial_merge_size.expect("Qwen3-VL")`.
    pub spatial_merge_size: u32,
    /// Per-channel mean (Qwen3-VL canonical: `[0.48145466, 0.4578275,
    /// 0.40821073]` — OpenAI CLIP defaults; verify per-mmproj). Sourced
    /// from `MmprojConfig.image_mean`.
    pub image_mean: [f32; 3],
    /// Per-channel std (Qwen3-VL canonical: `[0.26862954, 0.26130258,
    /// 0.27577711]`). Sourced from `MmprojConfig.image_std`.
    pub image_std: [f32; 3],
    /// Pixel-area lower bound (per peer `set_limit_image_tokens`). When
    /// the rounded-up size falls below this floor, the smart-resize
    /// upscales to meet it.
    pub image_min_pixels: u64,
    /// Pixel-area upper bound. When the rounded-up size exceeds this
    /// ceiling, the smart-resize downscales to fit.
    pub image_max_pixels: u64,
}

impl Qwen3VlPreprocessConfig {
    /// Build from a parsed `MmprojConfig`. Falls back to peer's
    /// `set_limit_image_tokens(8, 4096)` defaults for the pixel bounds —
    /// these are NOT serialized in the GGUF metadata for canonical
    /// Qwen3-VL files (peer's `KEY_IMAGE_MIN_PIXELS` /
    /// `KEY_IMAGE_MAX_PIXELS` reads at clip.cpp:1294 are scoped to
    /// `DOTS_OCR` and `KIMIK25` only, NOT the QWEN*VL projectors —
    /// those use the hard-coded 8/4096 token limits at clip.cpp:1361).
    ///
    /// # Errors
    /// - `MmprojConfig.spatial_merge_size` is `None` (caller must supply
    ///   a Qwen3-VL mmproj; the dispatch site already enforces this).
    /// - `patch_size` or `spatial_merge_size` is 0.
    pub fn from_mmproj(cfg: &super::mmproj::MmprojConfig) -> anyhow::Result<Self> {
        let sm = cfg.spatial_merge_size.ok_or_else(|| {
            anyhow!(
                "Qwen3VlPreprocessConfig::from_mmproj: MmprojConfig.spatial_merge_size is None \
                 — Qwen3-VL mmproj must carry `clip.vision.spatial_merge_size`"
            )
        })?;
        if cfg.patch_size == 0 || sm == 0 {
            return Err(anyhow!(
                "Qwen3VlPreprocessConfig::from_mmproj: patch_size ({}) and \
                 spatial_merge_size ({}) must be > 0",
                cfg.patch_size,
                sm
            ));
        }
        // Legacy projector artifacts do not carry processor bounds. Preserve
        // their established token-derived defaults, while preferring exact
        // bounds embedded by current hf2q conversion.
        let patch_area: u64 = (cfg.patch_size as u64).pow(2) * (sm as u64).pow(2);
        let image_min_pixels: u64 = cfg
            .image_min_pixels
            .map(u64::from)
            .unwrap_or(8 * patch_area);
        let image_max_pixels: u64 = cfg
            .image_max_pixels
            .map(u64::from)
            .unwrap_or(4096 * patch_area);
        Ok(Self {
            patch_size: cfg.patch_size,
            spatial_merge_size: sm,
            image_mean: cfg.image_mean,
            image_std: cfg.image_std,
            image_min_pixels,
            image_max_pixels,
        })
    }
}

/// Output of `preprocess_qwen3vl` — variable-resolution pixel tensor in
/// CHW layout plus the post-resize patch grid the placeholder expansion
/// + 3D-mRoPE position synthesis consume.
///
/// **ADR-005 iter-225 Phase-2 (LANDED)**: the ViT
/// `compute_vision_embeddings_gpu_qwen3vl` now accepts genuinely
/// rectangular `[3, target_h, target_w]` input. The center-pad chain
/// is GONE; this preprocessor's output is the smart-resized pixel
/// grid directly:
///
///   1. Smart-resize per peer `calc_size_preserved_ratio` → variable
///      `(target_w, target_h)` aligned to `(patch_size *
///      spatial_merge_size)`.
///   2. Bilinear-resize the source image to that variable target.
///   3. Pixel-normalize CHW → `pixel_values` (length =
///      `3 * target_w * target_h`).
///
/// The reported `n_x_token, n_y_token, n_image_tokens` are the
/// per-image post-merge grid (`target_w / (patch * sm)`,
/// `target_h / (patch * sm)`); they vary across images with different
/// aspect ratios (e.g. landscape 1024×576 → 16×9 = 144 tokens vs
/// canonical Phase-1 24×24 = 576). Total token count for a particular
/// image = `n_x_token * n_y_token`.
///
/// `target_size` is preserved as the trained ViT canvas size (=
/// `mmproj.image_size`) for backward-compat reporting; the
/// authoritative pixel-grid dimensions live in
/// `target_pixel_grid()` (= `(target_w, target_h)`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlPreprocessed {
    /// Flat `[3, target_h, target_w]` row-major (CHW) tensor.
    /// Caller passes this through as `VisionInput::Siglip49(...)`'s
    /// `pixel_values` and threads `target_pixel_grid()` into
    /// `PreprocessedImage::{pixel_w, pixel_h}` so the ViT consumes the
    /// rectangular grid directly.
    pub pixel_values: Vec<f32>,
    /// Trained ViT canvas size in pixels (= `mmproj.image_size`).
    /// Retained for backward-compat reporting; consumers should read
    /// the per-image rectangular grid from `target_pixel_grid()`.
    pub target_size: u32,
    /// Smart-resized pixel grid width (post-resize, pre-patch). Aligned
    /// to `patch_size * spatial_merge_size`.
    pub target_w: u32,
    /// Smart-resized pixel grid height (post-resize, pre-patch).
    /// Aligned to `patch_size * spatial_merge_size`.
    pub target_h: u32,
    /// Post-merge token grid dimension along the W axis (=
    /// `target_w / (patch * sm)`). Used by 3D-mRoPE position
    /// synthesis: image-patch token at post-merge index `i` has
    /// position `[t, i/n_x_token, i%n_x_token, 0]` (per peer
    /// `tools/mtmd/mtmd.cpp:1295-1304`
    /// `mtmd_image_tokens_get_decoder_pos` with `MTMD_POS_TYPE_MROPE`).
    pub n_x_token: u32,
    /// Post-merge token grid dimension along the H axis (=
    /// `target_h / (patch * sm)`).
    pub n_y_token: u32,
    /// Total post-merge image token count = `n_x_token * n_y_token`.
    /// This is what `expand_image_placeholders` uses to expand the
    /// `<|image_pad|>` placeholder into a contiguous run of repeats.
    pub n_image_tokens: u32,
}

impl Qwen3VlPreprocessed {
    /// Authoritative `(W, H)` pixel grid post-smart-resize. Use this
    /// to populate `PreprocessedImage::{pixel_w, pixel_h}` so the ViT
    /// consumes the rectangular content directly (Phase-2 contract).
    pub fn target_pixel_grid(&self) -> (u32, u32) {
        (self.target_w, self.target_h)
    }
}

/// Variable-resolution preprocessor for Qwen vision images.
///
/// The source processor uses variable-resolution smart resize with bicubic
/// sampling. The Phase-1 center-pad accommodation has been removed; the ViT
/// `compute_vision_embeddings_gpu_qwen3vl` now consumes the rectangular
/// `[3, target_h, target_w]` tensor directly:
///
///   1. Decode image bytes (PNG/JPEG; `image::guess_format` rejects
///      anything else).
///   2. Compute `(target_w, target_h)` via
///      `calc_size_preserved_ratio(orig_size, align_size=patch*sm,
///      min_pixels, max_pixels)`. This is "smart_resize" from the HF
///      transformers code — aspect ratio preserved, both axes aligned
///      to `align_size`, area clamped to `[min_pixels, max_pixels]`.
///   3. Bicubic resize the source RGB to `(target_w, target_h)`.
///   4. Pixel-normalize CHW row-major into `pixel_values` (length =
///      `3 * target_w * target_h`, NO padding).
///
/// **`image_size` parameter** (preserved): retained for the
/// backward-compat single-square-canvas reporting path. When the
/// smart-resize yields exactly `(image_size, image_size)` the output
/// is byte-equivalent to the Phase-1 path. The token grid
/// `(n_x_token, n_y_token)` is now PER-IMAGE, derived from
/// `(target_w / stride, target_h / stride)` — different aspect ratios
/// produce different token counts.
///
/// # Errors
/// - Image format not PNG/JPEG.
/// - `image::load_from_memory` decode failure (truncated / corrupt).
/// - Original image has zero dimension.
/// - `cfg.patch_size * cfg.spatial_merge_size == 0`.
/// - `cfg.image_min_pixels > cfg.image_max_pixels`.
/// - `image_size` is not a positive multiple of `patch_size *
///   spatial_merge_size` (preserved as a sanity check on the canonical
///   canvas).
pub fn preprocess_qwen3vl(
    bytes: &[u8],
    cfg: &Qwen3VlPreprocessConfig,
    image_size: u32,
) -> Result<Qwen3VlPreprocessed> {
    if cfg.patch_size == 0 || cfg.spatial_merge_size == 0 {
        return Err(anyhow!(
            "qwen3vl preprocess: patch_size ({}) and spatial_merge_size ({}) \
             must both be > 0",
            cfg.patch_size,
            cfg.spatial_merge_size
        ));
    }
    let stride = cfg.patch_size * cfg.spatial_merge_size;
    if image_size == 0 || image_size % stride != 0 {
        return Err(anyhow!(
            "qwen3vl preprocess: image_size ({}) must be a positive multiple \
             of patch_size ({}) * spatial_merge_size ({}) = {}",
            image_size,
            cfg.patch_size,
            cfg.spatial_merge_size,
            stride
        ));
    }
    if cfg.image_min_pixels > cfg.image_max_pixels {
        return Err(anyhow!(
            "qwen3vl preprocess: image_min_pixels ({}) > image_max_pixels ({})",
            cfg.image_min_pixels,
            cfg.image_max_pixels
        ));
    }

    let src_rgb = decode_rgb(bytes)?;
    let (orig_w, orig_h) = src_rgb.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err(anyhow!("qwen3vl preprocess: image has zero dimension"));
    }
    let longer = orig_w.max(orig_h) as u64;
    let shorter = orig_w.min(orig_h) as u64;
    if longer > shorter.saturating_mul(200) {
        return Err(anyhow!(
            "qwen3vl preprocess: absolute aspect ratio must be at most 200, got {}x{}",
            orig_w,
            orig_h
        ));
    }

    // Variable-resolution smart-resize is governed by the source
    // processor's exact pixel-area bounds. `image_size` describes the
    // learned position-table grid; it is not a per-axis resize ceiling.
    // Wide and tall inputs can therefore exceed it along one axis while
    // remaining within the validated total pixel budget.
    let (smart_w, smart_h) = qwen3vl_calc_size_preserved_ratio(
        orig_w,
        orig_h,
        stride,
        cfg.image_min_pixels,
        cfg.image_max_pixels,
    )?;

    let (target_w, target_h) = (smart_w, smart_h);

    // Sanity (defense-in-depth): both axes are stride-aligned and
    // non-zero. Any failure indicates a smart-resize contract bug.
    if target_w == 0 || target_h == 0 {
        return Err(anyhow!(
            "qwen3vl preprocess: smart-resize produced degenerate target \
             ({target_w}x{target_h}) for input ({orig_w}x{orig_h})"
        ));
    }
    if target_w % stride != 0 || target_h % stride != 0 {
        return Err(anyhow!(
            "qwen3vl preprocess: smart-resized target ({target_w}x{target_h}) not \
             stride-aligned (stride={stride})"
        ));
    }

    // Step 3: bicubic resize. This is a distinct family contract; the
    // corner-aligned bilinear helper used by Gemma must not be reused here.
    let resized = super::resize_bicubic::resize_rgb8(&src_rgb, target_w, target_h);

    // Step 4: HWC → CHW + per-channel normalize. Output shape is
    // `[3, target_h, target_w]` (CHW row-major) — NO center-pad.
    let tw_us = target_w as usize;
    let th_us = target_h as usize;
    let hw = th_us * tw_us;
    let mut pixel_values = vec![0f32; 3 * hw];
    for (y, row) in resized.rows().enumerate() {
        for (x, pix) in row.enumerate() {
            let idx = y * tw_us + x;
            for c in 0..3 {
                let v = (pix[c] as f32 / 255.0 - cfg.image_mean[c]) / cfg.image_std[c];
                pixel_values[c * hw + idx] = v;
            }
        }
    }

    // Phase-2 per-image token grid: `n_x_token = target_w / stride`,
    // `n_y_token = target_h / stride`. Variable across images with
    // different aspect ratios.
    let n_x_token = target_w / stride;
    let n_y_token = target_h / stride;
    let n_image_tokens = n_x_token * n_y_token;

    Ok(Qwen3VlPreprocessed {
        pixel_values,
        target_size: image_size,
        target_w,
        target_h,
        n_x_token,
        n_y_token,
        n_image_tokens,
    })
}

/// Smart-resize contract for the Qwen vision image processor.
/// Algorithm:
///   - `align_size` MUST be > 0.
///   - Always align up first: `h_bar = max(align, round_by(h))`,
///     `w_bar = max(align, round_by(w))` where
///     `round_by(x) = round(x/align)*align`.
///   - If `h_bar*w_bar > max_pixels`:
///     `beta = sqrt(h*w / max_pixels)`,
///     `h_bar = max(align, floor_by(h/beta))`,
///     `w_bar = max(align, floor_by(w/beta))`.
///   - Else if `h_bar*w_bar < min_pixels`:
///     `beta = sqrt(min_pixels / (h*w))`,
///     `h_bar = ceil_by(h*beta)`, `w_bar = ceil_by(w*beta)`.
///
/// Returns `(target_w, target_h)`.
fn qwen3vl_calc_size_preserved_ratio(
    orig_w: u32,
    orig_h: u32,
    align_size: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32)> {
    let align: u64 = align_size as u64;
    if align == 0 {
        return Err(anyhow!("qwen3vl smart_resize: align_size must be > 0"));
    }
    let width = orig_w as u64;
    let height = orig_h as u64;
    if width == 0 || height == 0 {
        return Err(anyhow!(
            "qwen3vl smart_resize: input dimensions must be > 0"
        ));
    }
    if width.max(height) > width.min(height).saturating_mul(200) {
        return Err(anyhow!(
            "qwen3vl smart_resize: absolute aspect ratio must be at most 200, got {}x{}",
            orig_w,
            orig_h
        ));
    }

    let round_by = |x: f64| -> u64 { ((x / align as f64).round() as i64).max(0) as u64 * align };
    let ceil_by = |x: f64| -> u64 { ((x / align as f64).ceil() as i64).max(0) as u64 * align };
    let floor_by = |x: f64| -> u64 { ((x / align as f64).floor() as i64).max(0) as u64 * align };

    let mut h_bar: u64 = align.max(round_by(height as f64));
    let mut w_bar: u64 = align.max(round_by(width as f64));

    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = align.max(floor_by(height as f64 / beta));
        w_bar = align.max(floor_by(width as f64 / beta));
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ceil_by(height as f64 * beta);
        w_bar = ceil_by(width as f64 * beta);
    }

    if h_bar == 0 || w_bar == 0 || h_bar > u32::MAX as u64 || w_bar > u32::MAX as u64 {
        return Err(anyhow!(
            "qwen3vl smart_resize: degenerate output ({} x {}) for input ({} x {})",
            w_bar,
            h_bar,
            orig_w,
            orig_h
        ));
    }
    Ok((w_bar as u32, h_bar as u32))
}
