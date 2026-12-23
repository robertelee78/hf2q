//! Pictures of a request. Every turn sends all pictures of the conversation
//! again, so one that was read before is known by its digest and is decoded
//! again only when the vision tower needs it. No filesystem or URL I/O.
use super::{invalid, unsupported, ApiError, Chat};
use crate::core::inkling_encoding::ImageSize;
use crate::inference::{
    models::inkling2_loop::{
        vision::{on_checkerboard, Image},
        MAX_DECODED_PIXELS, MAX_IMAGE_TOKENS,
    },
    vision::resize_bicubic::resize_rgb8,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::Cursor,
    ops::Range,
    sync::{mpsc, Arc, LazyLock, Mutex, PoisonError},
};
use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
use zune_jpeg::JpegDecoder;

/// Side of the square that becomes one token.
const BLOCK: usize = 40;
const PARAM: &str = "messages.content.image_url";
/// One picture is decoded at a time, for all requests together.
static DECODING: Mutex<()> = Mutex::new(());

pub(crate) struct Pixels {
    size: ImageSize,
    channels: usize,
    bytes: Vec<u8>,
}

impl Pixels {
    pub fn view(&self) -> Image<'_> {
        Image {
            bytes: &self.bytes,
            width: self.size.width as usize,
            height: self.size.height as usize,
            channels: self.channels,
            grid: self.size.grid(),
        }
    }

    fn digest(&self) -> [u8; 32] {
        Sha256::new()
            .chain_update(b"inkling2/pixels/v1\0")
            .chain_update([self.channels as u8])
            .chain_update(self.size.width.to_le_bytes())
            .chain_update(self.size.height.to_le_bytes())
            .chain_update(&self.bytes)
            .finalize()
            .into()
    }
}

/// One picture of the prompt, still encoded.
pub(crate) struct Picture {
    pub start: usize,
    /// Of the pixels the model sees.
    pub digest: [u8; 32],
    size: ImageSize,
    bytes: Arc<Vec<u8>>,
}

impl Picture {
    pub fn tokens(&self) -> usize {
        let [_, rows, columns] = self.size.grid();
        rows * columns
    }

    /// Decode beside the caller, who may serve others meanwhile.
    pub fn decode(&self) -> std::io::Result<mpsc::Receiver<Result<Pixels, String>>> {
        let (tx, rx) = mpsc::sync_channel(1);
        let bytes = self.bytes.clone();
        std::thread::Builder::new()
            .name("inkling-picture".into())
            .spawn(move || {
                let _ = tx.send(decode(&bytes));
            })?;
        Ok(rx)
    }
}

struct Source {
    bytes: Vec<u8>,
    pixels: [u8; 32],
}

pub(super) struct Inspected {
    pub sizes: Vec<ImageSize>,
    sources: Vec<Source>,
}

/// The size the model sees: the picture's own, as in the model's processor. One
/// with more tokens than the vision tower takes is scaled down in proportion.
fn fitted(width: u32, height: u32) -> ImageSize {
    let own = ImageSize { width, height };
    let most = MAX_IMAGE_TOKENS * BLOCK * BLOCK;
    let [_, rows, columns] = own.grid();
    if rows * columns <= MAX_IMAGE_TOKENS {
        return own;
    }
    // Same rule as the peer: round, then shrink, then cut the longer side.
    let (w, h) = (width as usize, height as usize);
    let round = |x: usize| ((x as f64 / BLOCK as f64).round() as usize * BLOCK).max(BLOCK);
    let (mut rw, mut rh) = (round(w), round(h));
    if rw * rh > most {
        let beta = ((w * h) as f64 / most as f64).sqrt();
        let down = |x: usize| ((x as f64 / beta / BLOCK as f64) as usize * BLOCK).max(BLOCK);
        (rw, rh) = (down(w), down(h));
    }
    if rw * rh > most {
        let (long, short) = if rw > rh {
            (&mut rw, rh)
        } else {
            (&mut rh, rw)
        };
        *long = (most / short / BLOCK * BLOCK).max(BLOCK);
    }
    ImageSize {
        width: rw as u32,
        height: rh as u32,
    }
}

fn guard(width: u32, height: u32) -> Result<(), String> {
    // JPEG cannot be longer; a hair-thin picture would grow when it is scaled.
    if width.max(height) > u16::MAX.into() {
        return Err(format!(
            "the picture has {width}x{height} pixels; no side may be over {}",
            u16::MAX
        ));
    }
    let pixels = width as usize * height as usize;
    match pixels {
        0 => Err("the picture is empty".into()),
        1..=MAX_DECODED_PIXELS => Ok(()),
        _ => Err(format!(
            "the picture has {width}x{height} pixels; at most {MAX_DECODED_PIXELS} can be read"
        )),
    }
}

fn decode(bytes: &[u8]) -> Result<Pixels, String> {
    let _one = DECODING.lock().unwrap_or_else(PoisonError::into_inner);
    let broken = |e: &dyn std::fmt::Display| format!("the picture file cannot be read: {e}");
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| broken(&e))?;
    let (mut image, turn) = match reader.format() {
        // image's own JPEG wrapper shows the readable part of a damaged file.
        Some(ImageFormat::Jpeg) => {
            let side = u16::MAX.into();
            let options = DecoderOptions::default()
                .set_strict_mode(true)
                .set_max_width(side)
                .set_max_height(side)
                .jpeg_set_out_colorspace(ColorSpace::RGB);
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
            decoder.decode_headers().map_err(|e| broken(&e))?;
            let (width, height) = decoder.dimensions().ok_or("the picture file has no size")?;
            let (width, height) = (width as u32, height as u32);
            guard(width, height)?;
            let pixels = decoder.decode().map_err(|e| broken(&e))?;
            let image = RgbImage::from_raw(width, height, pixels)
                .map(DynamicImage::from)
                .ok_or("the picture file is incomplete")?;
            let turn = decoder
                .exif()
                .and_then(|exif| Orientation::from_exif_chunk(exif));
            (image, turn)
        }
        Some(ImageFormat::Png | ImageFormat::WebP | ImageFormat::Gif) => {
            let mut limits = Limits::default();
            limits.max_alloc = Some(4 * MAX_DECODED_PIXELS as u64);
            reader.limits(limits);
            let mut decoder = reader.into_decoder().map_err(|e| broken(&e))?;
            let (width, height) = decoder.dimensions();
            guard(width, height)?;
            if decoder.total_bytes() > 4 * MAX_DECODED_PIXELS as u64 {
                return Err(format!(
                    "the picture has {width}x{height} pixels of {:?}, more than can be read",
                    decoder.color_type()
                ));
            }
            let turn = decoder.orientation().ok();
            // The first frame of an animated GIF or WebP.
            let image = DynamicImage::from_decoder(decoder).map_err(|e| broken(&e))?;
            (image, turn)
        }
        _ => return Err("send a PNG, JPEG, WebP or GIF picture".into()),
    };
    // Phones store upright photos sideways and say so in the file.
    image.apply_orientation(turn.unwrap_or(Orientation::NoTransforms));
    let (width, height) = (image.width(), image.height());
    let size = fitted(width, height);
    let scaled = (size.width, size.height) != (width, height);
    let (channels, bytes) = if !image.color().has_alpha() {
        let rgb = image.into_rgb8();
        let rgb = if scaled {
            resize_rgb8(&rgb, size.width, size.height)
        } else {
            rgb
        };
        (3, rgb.into_raw())
    } else if scaled {
        // The processor puts transparent pixels on its checkerboard first.
        let rgba = image.into_rgba8();
        let rgb = RgbImage::from_fn(width, height, |x, y| {
            Rgb(on_checkerboard(
                x as usize,
                y as usize,
                rgba.get_pixel(x, y).0,
            ))
        });
        drop(rgba);
        (3, resize_rgb8(&rgb, size.width, size.height).into_raw())
    } else {
        (4, image.into_rgba8().into_raw())
    };
    Ok(Pixels {
        size,
        channels,
        bytes,
    })
}

fn source(url: &str) -> Result<(ImageSize, Source), ApiError> {
    static SEEN: LazyLock<Mutex<HashMap<[u8; 32], (ImageSize, [u8; 32])>>> =
        LazyLock::new(Mutex::default);
    let seen = || SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    let (kind, data) = url
        .strip_prefix("data:")
        .and_then(|inline| inline.split_once(";base64,"))
        .ok_or_else(|| {
            invalid(
                PARAM,
                "send the picture itself as a data:image/<type>;base64, URL",
            )
        })?;
    if !kind.starts_with("image/") {
        return Err(unsupported(PARAM));
    }
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| invalid(PARAM, "the picture is not valid base64"))?;
    let file = Sha256::digest(&bytes).into();
    let known = seen().get(&file).copied();
    let (size, pixels) = match known {
        Some(known) => known,
        None => {
            let decoded = decode(&bytes).map_err(|e| invalid(PARAM, e))?;
            let known = (decoded.size, decoded.digest());
            let mut seen = seen();
            if seen.len() >= 4096 {
                seen.clear();
            }
            seen.insert(file, known);
            known
        }
    };
    Ok((size, Source { bytes, pixels }))
}

pub(super) fn inspect(chat: &Chat) -> Result<Inspected, ApiError> {
    let urls = chat.image_urls().ok_or_else(|| unsupported("messages"))?;
    let (sizes, sources) = urls
        .into_iter()
        .map(source)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    Ok(Inspected { sizes, sources })
}

impl Inspected {
    pub fn bind(self, spans: Vec<Range<usize>>) -> Vec<Picture> {
        // The renderer binds exactly one span per size.
        self.sources
            .into_iter()
            .zip(self.sizes)
            .zip(spans)
            .map(|((source, size), span)| Picture {
                start: span.start,
                digest: source.pixels,
                size,
                bytes: Arc::new(source.bytes),
            })
            .collect()
    }
}
