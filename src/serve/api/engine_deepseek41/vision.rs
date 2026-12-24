//! Resolve only E1's structured image records, in *rendered* order (tool
//! results may have moved). GPU encoding stays on the owning slot worker.
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

use super::super::{engine::supervised_gpu_call, engine_supervisor::EngineSupervisor};
use crate::core::deepseek_v41_encoding::OrderedValue;
use crate::inference::models::deepseek4::flash1017::ImageSpan;
use crate::inference::vision::{
    deepseek41::{prepare, PreparedImage, VisionEncoder, MAX_IMAGE_TOKENS},
    load_image_bytes, parse_image_url,
    preprocess::decode_rgb,
    PromptPictures,
};

/// Images per slot that admission reserves memory for. A conversation may hold
/// more: the pixels of the others are made again from the file when needed.
pub(crate) const RESERVED_IMAGES: usize = 4;
const IMAGE_ID: u32 = 129_264;

#[derive(Clone)]
pub(crate) struct PromptImages {
    /// First row, the image, and the file it came from.
    spans: Vec<(usize, PreparedImage, Vec<u8>)>,
    pub pictures: PromptPictures,
}

impl std::fmt::Debug for PromptImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptImages")
            .field("count", &self.len())
            .finish_non_exhaustive()
    }
}

impl PromptImages {
    pub fn len(&self) -> usize {
        self.spans.len()
    }
    pub fn tokens(&self) -> usize {
        self.spans.iter().map(|(_, image, _)| image.types.len()).sum()
    }

    /// A prompt that outgrows `context` ends early, without its last images:
    /// the caller refuses it by its length.
    pub fn expand(
        tokens: &[u32],
        records: &[OrderedValue],
        context: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<u32>, Self)> {
        ensure!(
            tokens.iter().filter(|&&id| id == IMAGE_ID).count() == records.len(),
            "image placeholder count does not match structured inputs"
        );
        let mut spans = Vec::with_capacity(records.len());
        let mut expanded =
            Vec::with_capacity(tokens.len() + records.len().min(16) * (MAX_IMAGE_TOKENS as usize - 1));
        let mut pictures = Vec::with_capacity(records.len());
        let mut from = 0;
        for (index, record) in records.iter().enumerate() {
            ensure!(
                !cancel.is_some_and(|flag| flag.load(Ordering::Acquire)),
                "request cancelled during vision preparation"
            );
            let url = match record {
                OrderedValue::Object(fields) => {
                    fields.iter().find_map(|(key, value)| match value {
                        OrderedValue::String(s) if key == "url" => Some(s.as_str()),
                        _ => None,
                    })
                }
                _ => None,
            }
            .context("expected image_url")?;
            let (file, rgb) = (|| -> Result<_> {
                let bytes = load_image_bytes(&parse_image_url(url)?)?;
                let rgb = decode_rgb(&bytes)?;
                Ok((bytes, rgb))
            })()
            .with_context(|| {
                format!(
                    "cannot load or decode image {} as bounded PNG or JPEG",
                    index + 1
                )
            })?;
            let image = prepare(&rgb)?;
            let position = tokens[from..]
                .iter()
                .position(|&id| id == IMAGE_ID)
                .context("missing image placeholder")?
                + from;
            expanded.extend_from_slice(&tokens[from..position]);
            from = position + 1;
            let start = expanded.len();
            // The session owns one immutable projector. Bind decoded content,
            // not a URL, compressed file, or the repeated placeholder IDs.
            let mut digest = Sha256::new();
            digest.update(b"hf2q-deepseek41v-rgb8-v1\0");
            digest.update(rgb.width().to_le_bytes());
            digest.update(rgb.height().to_le_bytes());
            digest.update(rgb.as_raw());
            digest.update(&image.types);
            pictures.push((start, digest.finalize().into()));
            expanded.resize(start + image.types.len(), IMAGE_ID);
            spans.push((start, image, file));
            // New images are usually the last ones; the cache holds the others.
            if let Some(early) = spans.len().checked_sub(RESERVED_IMAGES + 1) {
                spans[early].1.patches = Vec::new();
            }
            if expanded.len() >= context {
                break;
            }
        }
        expanded.extend_from_slice(&tokens[from..]);
        Ok((
            expanded,
            Self {
                spans,
                pictures: PromptPictures::new(pictures),
            },
        ))
    }

    /// Make `encoded` hold the images that the prompt rows `rows` need, but
    /// compute at most `most` more. Whether it holds them all.
    pub(in crate::serve::api) fn encode(
        &self,
        encoder: Option<&mut VisionEncoder>,
        supervisor: &EngineSupervisor,
        rows: Range<usize>,
        most: &mut usize,
        encoded: &mut Vec<ImageSpan>,
    ) -> Result<bool> {
        let needed = self.spans.iter().filter(|(start, image, _)| {
            *start < rows.end && start + image.types.len() > rows.start
        });
        encoded.retain(|span| needed.clone().any(|(start, ..)| *start == span.start));
        let Some(encoder) = encoder else {
            ensure!(needed.count() == 0, "DeepSeek-V4.1 vision is not enabled");
            return Ok(true);
        };
        for (start, image, file) in needed {
            if encoded.iter().all(|span| span.start != *start) {
                if *most == 0 {
                    return Ok(false);
                }
                *most -= 1;
                let begun = std::time::Instant::now();
                let embeddings = supervised_gpu_call(supervisor, "deepseek41_vision", || {
                    if image.patches.is_empty() {
                        encoder.encode(&prepare(&decode_rgb(file)?)?)
                    } else {
                        encoder.encode(image)
                    }
                })?;
                tracing::debug!(
                    row = start, from_file = image.patches.is_empty(), ms = begun.elapsed().as_millis() as u64,
                    "V4.1 picture encoded"
                );
                encoded.push(ImageSpan { start: *start, embeddings });
            }
        }
        Ok(true)
    }

    /// Free the images that end before `row`; the cache holds them.
    pub fn release(&mut self, row: usize) {
        self.spans.retain(|(start, image, _)| start + image.types.len() > row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    fn record(color: [u8; 3]) -> OrderedValue {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(11, 9, image::Rgb(color))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let payload = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
        OrderedValue::Object(vec![(
            "url".into(),
            OrderedValue::String(format!("data:image/png;base64,{payload}")),
        )])
    }
    #[test]
    fn equal_grids_different_pixels_or_order_never_share_a_prefix() -> Result<()> {
        let red = record([255, 0, 0]);
        let blue = record([0, 0, 255]);
        let ids = [5, IMAGE_ID, 8, IMAGE_ID, 6];
        let (tokens, a) = PromptImages::expand(&ids, &[red.clone(), blue.clone()], usize::MAX, None)?;
        let (other, b) = PromptImages::expand(&ids, &[blue.clone(), red.clone()], usize::MAX, None)?;
        assert_eq!(tokens, other);
        assert_ne!(a.pictures, b.pictures);
        assert_eq!(
            a.pictures,
            PromptImages::expand(&ids, &[red, blue], usize::MAX, None)?
                .1
                .pictures
        );
        let n = a.spans[0].1.types.len();
        assert_eq!(a.spans[0].0, 1);
        assert_eq!(a.spans[1].0, n + 2);
        assert_eq!(tokens.len(), 2 * n + 3);
        assert_eq!(tokens[n + 1], 8);
        for (start, image, _) in &a.spans {
            assert!(tokens[*start..*start + n].iter().all(|&id| id == IMAGE_ID));
            assert_eq!(image.types[0], 0);
            assert_eq!(image.types[n - 1], 3);
            for row in image.types[1..n - 1].chunks(image.llm_w + 1) {
                assert!(row[..image.llm_w].iter().all(|&kind| kind == 1));
                assert_eq!(row[image.llm_w], 2);
            }
        }
        Ok(())
    }
    #[test]
    fn reject_ambiguous_images_before_decode() {
        let image = record([1, 2, 3]);
        for ids in [&[7][..], &[IMAGE_ID, IMAGE_ID]] {
            assert!(
                PromptImages::expand(ids, std::slice::from_ref(&image), usize::MAX, None)
                    .unwrap_err()
                    .to_string()
                    .contains("placeholder")
            );
        }
    }
}
