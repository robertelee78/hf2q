//! Inspect headers before rendering; retain only encoded sources until the
//! native projection owner validates their pixels. No filesystem or URL I/O.
use super::{invalid, unsupported, ApiError, Chat};
use crate::core::inkling_encoding::ImageSize;
use crate::inference::models::inkling2_loop::{
    vision::Image, MAX_IMAGES, MAX_IMAGE_PIXELS, MAX_IMAGE_TOKENS,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::png::PngDecoder, ColorType, ImageDecoder, Limits};
use sha2::{Digest, Sha256};
use std::{
    io::Cursor,
    ops::Range,
    sync::{Mutex, MutexGuard},
};
use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
use zune_jpeg::JpegDecoder;

// The 8 MiB HTTP envelope permits at most 6 MiB of compressed data.
const MAX_URI_BYTES: usize = 8 << 20;
const DECODER_BUDGET: u64 = 32 << 20;
const PARAM: &str = "messages.content.image_url";
// Blocking preparation is already off the async executor. Only image work
// acquires this grant; text rendering/tokenization keeps its existing path.
static PREPARATION: Mutex<()> = Mutex::new(());

pub(crate) struct Media {
    pub start: usize,
    pub digest: [u8; 32],
    size: ImageSize,
    channels: usize,
    pixels: Vec<u8>,
}

impl Media {
    pub fn view(&self) -> Image<'_> {
        Image {
            bytes: &self.pixels,
            width: self.size.width as usize,
            height: self.size.height as usize,
            channels: self.channels,
            grid: self.size.grid(),
        }
    }
}

pub(crate) struct EncodedMedia {
    start: usize,
    size: ImageSize,
    source: Source,
}

enum Decoder<'a> {
    Png(Box<PngDecoder<Cursor<&'a [u8]>>>),
    Jpeg(Box<JpegDecoder<ZCursor<&'a [u8]>>>),
}

struct Source {
    bytes: Vec<u8>,
    png: bool,
    channels: u8,
    digest: [u8; 32],
}

pub(super) struct Inspected {
    pub sizes: Vec<ImageSize>,
    sources: Vec<Source>,
    // Retain through render/bind (or any early error) in the blocking task,
    // even if its awaiting HTTP future has already been cancelled.
    _preparation: Option<MutexGuard<'static, ()>>,
}

fn corrupt<E>(_: E) -> ApiError {
    invalid(PARAM, "corrupt or oversized PNG/JPEG image")
}

fn source(url: &str, count: usize) -> Result<(ImageSize, Source), ApiError> {
    let inline = url.strip_prefix("data:").ok_or_else(|| {
        ApiError::unsupported_input(PARAM, "only inline image data URIs are supported")
    })?;
    let (mime, data) = inline
        .split_once(',')
        .ok_or_else(|| invalid(PARAM, "expected an inline PNG or JPEG data URI"))?;
    let png = match mime {
        "image/png;base64" => true,
        "image/jpeg;base64" | "image/jpg;base64" => false,
        _ => return Err(unsupported(PARAM)),
    };
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| invalid(PARAM, "invalid base64 image data"))?;
    // Some codecs can return a frame from a truncated stream. Require its
    // end marker as well as decoding with the declared format, not a guess.
    let trailer: &[u8] = if png {
        b"\0\0\0\0IEND\xaeB`\x82"
    } else {
        b"\xff\xd9"
    };
    if !bytes.ends_with(trailer) {
        return Err(invalid(PARAM, "truncated or mismatched image data"));
    }
    let (_, size, channels) = decoder(&bytes, png, count)?;
    let mut hash = Sha256::new();
    hash.update(b"inkling2/native-rgb-checkerboard-40/v1\0");
    hash.update(&bytes);
    hash.update(size.width.to_le_bytes());
    hash.update(size.height.to_le_bytes());
    hash.update([channels]);
    for dimension in size.grid() {
        hash.update((dimension as u32).to_le_bytes());
    }
    let source = Source {
        bytes,
        png,
        channels,
        digest: hash.finalize().into(),
    };
    Ok((size, source))
}

fn decoder(bytes: &[u8], png: bool, count: usize) -> Result<(Decoder<'_>, ImageSize, u8), ApiError> {
    // A single row/column may consume the entire merged-token allowance.
    let max_dimension = 40 * MAX_IMAGE_TOKENS;
    let (decoder, (width, height), channels) = if png {
        // Header inspection never retains decoder scratch in the queue.
        let mut limits = Limits::default();
        limits.max_image_width = Some(max_dimension as u32);
        limits.max_image_height = limits.max_image_width;
        limits.max_alloc = Some(DECODER_BUDGET / count as u64);
        let decoder = PngDecoder::with_limits(Cursor::new(bytes), limits).map_err(corrupt)?;
        if decoder.is_apng().map_err(corrupt)? {
            return Err(unsupported(PARAM));
        }
        let color = decoder.color_type();
        if !matches!(color, ColorType::Rgb8 | ColorType::Rgba8) {
            return Err(ApiError::unsupported_input(PARAM, "expected RGB8 or RGBA8"));
        }
        let dimensions = decoder.dimensions();
        (
            Decoder::Png(Box::new(decoder)),
            dimensions,
            color.channel_count(),
        )
    } else {
        // image's JPEG wrapper recovers partial pixels on entropy errors.
        // Use the strict decoder for both header inspection and pixel reads.
        let options = DecoderOptions::default()
            .set_strict_mode(true)
            .set_max_width(max_dimension)
            .set_max_height(max_dimension)
            .jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        decoder.decode_headers().map_err(corrupt)?;
        if matches!(
            decoder.input_colorspace(),
            Some(ColorSpace::Luma | ColorSpace::LumaA)
        ) {
            return Err(ApiError::unsupported_input(PARAM, "expected RGB8 or RGBA8"));
        }
        let (width, height) = decoder.dimensions().expect("decoded JPEG headers");
        (
            Decoder::Jpeg(Box::new(decoder)),
            (width as u32, height as u32),
            3,
        )
    };
    Ok((decoder, ImageSize { width, height }, channels))
}

pub(super) fn inspect(chat: &Chat) -> Result<Inspected, ApiError> {
    let urls = chat
        .image_urls(MAX_IMAGES)
        .map_err(|e| invalid("messages", e))?
        .ok_or_else(|| unsupported("messages"))?;
    if urls.iter().map(|url| url.len()).sum::<usize>() > MAX_URI_BYTES {
        return Err(invalid(PARAM, "image payload exceeds 8 MiB"));
    }
    let count = urls.len();
    let preparation = if count == 0 {
        None
    } else {
        Some(PREPARATION.lock().map_err(|_| {
            ApiError::engine_failed("Inkling image preparation unavailable; restart the process")
        })?)
    };
    let mut sizes = Vec::with_capacity(count);
    let mut sources = Vec::with_capacity(count);
    let mut pixels = MAX_IMAGE_PIXELS as u64;
    let mut tokens = MAX_IMAGE_TOKENS;
    for url in urls {
        let (size, source) = source(url, count)?;
        pixels = pixels
            .checked_sub(u64::from(size.width) * u64::from(size.height))
            .ok_or_else(|| invalid(PARAM, format!("at most {MAX_IMAGE_PIXELS} decoded pixels")))?;
        tokens = tokens
            .checked_sub(size.patches().map_err(|e| invalid(PARAM, e))?)
            .ok_or_else(|| invalid(PARAM, format!("at most {MAX_IMAGE_TOKENS} image tokens")))?;
        sizes.push(size);
        sources.push(source);
    }
    Ok(Inspected {
        sizes,
        sources,
        _preparation: preparation,
    })
}

impl Inspected {
    pub fn bind(self, spans: Vec<Range<usize>>) -> Vec<EncodedMedia> {
        // S1 binds exactly one span per size and rejects unbound entries.
        self.sources
            .into_iter()
            .zip(self.sizes)
            .zip(spans)
            .map(|((source, size), span)| EncodedMedia {
                start: span.start,
                size,
                source,
            })
            .collect()
    }
}

impl EncodedMedia {
    pub fn decode(self) -> Result<Media, ApiError> {
        let channels = usize::from(self.source.channels);
        let mut pixels = vec![0; self.size.width as usize * self.size.height as usize * channels];
        // Only the projection front holds a decoder, borrowing the original
        // encoded buffer; do not copy it or decode pixels during inspection.
        match decoder(&self.source.bytes, self.source.png, 1)?.0 {
            Decoder::Png(decoder) => decoder.read_image(&mut pixels).map_err(corrupt)?,
            Decoder::Jpeg(mut decoder) => decoder.decode_into(&mut pixels).map_err(corrupt)?,
        }
        Ok(Media {
            start: self.start,
            digest: self.source.digest,
            size: self.size,
            channels,
            pixels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{
        codecs::jpeg::JpegEncoder, codecs::png::PngEncoder, ExtendedColorType, ImageEncoder,
    };
    use serde_json::{json, Value};

    fn inspect_messages(messages: Value) -> Result<Inspected, ApiError> {
        let body = serde_json::to_vec(&json!({"model":"m", "messages":messages})).unwrap();
        let (_, _, mut chat) = super::super::options(&body)?;
        chat.prepare_completion(0.9, true)
            .map_err(|e| invalid("messages", e))?;
        inspect(&chat)
    }

    fn jpeg() -> Vec<u8> {
        let mut bytes = Vec::new();
        JpegEncoder::new(&mut bytes)
            .write_image(&[23, 45, 67], 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        bytes
    }

    fn part(bytes: &[u8]) -> Value {
        let url = format!("data:image/jpeg;base64,{}", STANDARD.encode(bytes));
        json!({"type":"image_url", "image_url":{"url":url, "detail":"auto"}})
    }

    #[test]
    fn ordered_user_and_tool_images_preserve_alpha_grid_and_source_identity() {
        let mut png = Vec::new();
        let rgba = [97, 42, 12, 123].repeat(41);
        PngEncoder::new(&mut png)
            .write_image(&rgba, 41, 1, ExtendedColorType::Rgba8)
            .unwrap();
        let url = format!("data:image/png;base64,{}", STANDARD.encode(png));
        let bytes = jpeg();
        // A JPEG comment changes the source even when the decoded raster is identical.
        let mut changed = bytes.clone();
        changed.splice(2..2, [0xff, 0xfe, 0, 3, b'x']);
        let media = inspect_messages(json!([
            {"role":"user", "content":[part(&bytes), "then", {"type":"input_image", "image_url":url}]},
            {"role":"assistant", "tool_calls":[{"id":"a", "type":"function", "function":{"name":"look", "arguments":"{}"}}]},
            {"role":"tool", "tool_call_id":"a", "content":[part(&changed), part(&bytes)]}
        ]))
        .unwrap()
        .bind(vec![5..6, 12..14, 30..31, 35..36])
        .into_iter()
        .map(EncodedMedia::decode)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
        assert_eq!(media[0].view().channels, 3);
        let image = media[1].view();
        assert_eq!(image.grid, [1, 1, 2]);
        assert_eq!(image.bytes, rgba);
        assert_eq!(media[1].start, 12);
        assert_eq!(media[0].view().bytes, media[2].view().bytes);
        assert_ne!(media[0].digest, media[2].digest);
        assert_eq!(media[0].digest, media[3].digest);
    }

    #[test]
    fn unsupported_media_and_forged_geometry_cannot_fall_back_to_text() {
        let mut grid = part(&jpeg());
        grid["grid"] = json!([1, 1, 1]);
        let mut width = part(&jpeg());
        width["image_url"]["width"] = json!(1);
        for bad in [
            grid,
            width,
            json!({"type":"image"}),
            json!({"type":"image_url", "image_url":{"url":"https://example.com/test.png"}}),
            json!({"type":"input_image", "image_url":"data:image/png;base64,AAAA"}),
            json!({"type":"image_url", "image_url":"data:image/jpeg;base64,??"}),
            json!({"type":"text", "text":"hidden", "image_url":"ignored"}),
            json!({"type":"input_audio", "input_audio":{"data":"AAAA"}}),
            json!({"type":"video_url", "video_url":{"url":"file:///tmp/movie.mp4"}}),
        ] {
            let err = inspect_messages(json!([{"role":"user", "content":["look", bad]}]))
                .err()
                .unwrap();
            assert_eq!(err.status, 400);
        }
        for role in ["system", "assistant"] {
            let err = inspect_messages(json!([{"role":role, "content":[part(&jpeg())]}]))
                .err()
                .unwrap();
            assert_eq!(err.error.code.as_deref(), Some("capability_unsupported"));
        }
    }

    #[test]
    fn decoder_reports_corrupt_pixels_after_valid_header() {
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&[10, 20, 30], 1, 1, ExtendedColorType::Rgb8)
            .unwrap();
        let idat = png.windows(4).position(|p| p == b"IDAT").unwrap();
        png[idat + 4] = 0; // Invalid compression method in the zlib header.
        let url = format!("data:image/png;base64,{}", STANDARD.encode(png));
        let inspected = inspect_messages(json!([
            {"role":"user","content":[{"type":"image_url", "image_url":{"url":url}}]}
        ]))
        .unwrap();
        let err = inspected.bind(vec![3..4]).pop().unwrap().decode().err().unwrap();
        assert_eq!(err.status, 400);
        assert_eq!(err.error.code.as_deref(), Some("invalid_value"));
    }

    #[test]
    fn corrupt_jpeg_scan_with_valid_headers_and_eoi_is_not_recovered() {
        let mut bytes = jpeg();
        let sos = bytes.windows(2).position(|p| p == [0xff, 0xda]).unwrap();
        let length = u16::from_be_bytes([bytes[sos + 2], bytes[sos + 3]]);
        let scan = sos + 2 + usize::from(length);
        // A reserved marker in the entropy stream, not a stuffed 0xff byte.
        bytes[scan..scan + 2].copy_from_slice(&[0xff, 0x02]);
        let inspected =
            inspect_messages(json!([{"role":"user", "content":[part(&bytes)]}])).unwrap();
        let err = inspected.bind(vec![3..4]).pop().unwrap().decode().err().unwrap();
        assert_eq!(err.status, 400);
        assert_eq!(err.error.code.as_deref(), Some("invalid_value"));
    }

    #[test]
    fn aggregate_limits_consider_even_the_last_header_before_pixel_decode() {
        // Only header admission should run. The one-pixel scan is deliberately
        // not large enough to produce the declared image.
        let header = |width: u16, height: u16| {
            let mut bytes = jpeg();
            let sof = bytes.windows(2).position(|p| p == [0xff, 0xc0]).unwrap();
            bytes[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
            bytes[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
            part(&bytes)
        };
        for (parts, reason) in [
            (vec![header(2048, 2048), part(&jpeg())], "pixels"),
            (vec![header(40960, 1); 5], "tokens"),
            (vec![part(&jpeg()); MAX_IMAGES + 1], "images"),
        ] {
            let error = inspect_messages(json!([{"role":"user", "content":parts}]))
                .err()
                .unwrap();
            assert!(error.error.message.contains(reason), "{error:?}");
        }
    }
}
