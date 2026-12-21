//! Projected rows are absolute in the prompt, never relative to a prefill
//! chunk. Only the intersection belongs to this submission and this lane.
use super::super::forward_support::alloc_host_input;
use super::*;
use crate::inference::vision::deepseek41::MAX_IMAGE_TOKENS;
use half::bf16;
use mlx_native::ops::deepseek_hyper_connection::DEEPSEEK_HC_MULT;
use mlx_native::ops::repeat_tiled::{dispatch_repeat_tiled_f32, RepeatTiledParams};
use mlx_native::{embedding_gather_dense, EmbeddingDenseParams};
use std::ops::Range;

/// Complete V2 output, including start, row newlines and end.
pub(crate) struct ImageSpan {
    pub start: usize,
    pub embeddings: Vec<bf16>,
}

/// The cache hashes and commits `text`. Engram injection and MoE selection
/// consume its exact U8 representation. No mask survives on the verifier.
pub(super) struct ImageRows {
    pub(super) text: Vec<bool>,
    pub(super) mask: MlxBuffer,
    gathered: MlxBuffer,
}

fn intersections(
    images: &[ImageSpan],
    tokens: &[u32],
    start: usize,
    context: usize,
    hidden: usize,
    marker: u32,
    mut visit: impl FnMut(Range<usize>, &[bf16]) -> Result<()>,
) -> Result<()> {
    let end = start + tokens.len(); // begin_forward checked this append.
    let mut previous = 0;
    let mut cursor = 0;
    for image in images {
        let rows = image.embeddings.len() / hidden;
        ensure!(
            image.embeddings.len() % hidden == 0 && (4..=MAX_IMAGE_TOKENS as usize).contains(&rows),
            "invalid Flash-1017 image embedding extent for width {hidden}"
        );
        let limit = image.start.checked_add(rows).context("image span overflow")?;
        ensure!(
            image.start >= previous && limit <= context,
            "overlapping, unordered or out-of-context Flash-1017 image span"
        );
        previous = limit;
        let first = image.start.max(start);
        let last = limit.min(end);
        if first >= last {
            continue;
        }
        let local = first - start..last - start;
        ensure!(
            !tokens[cursor..local.start].contains(&marker)
                && tokens[local.clone()].iter().all(|&id| id == marker),
            "Flash-1017 image span does not match prompt tokens"
        );
        cursor = local.end;
        let offset = (first - image.start) * hidden;
        let source = &image.embeddings[offset..offset + local.len() * hidden];
        visit(local, source)?;
    }
    ensure!(
        !tokens[cursor..].contains(&marker),
        "Flash-1017 image token without projected rows"
    );
    Ok(())
}

impl ImageRows {
    pub(super) fn prepare(
        device: &MlxDevice,
        weights: &Deepseek4Weights,
        shape: DeepSeek41Shape,
        cache: &Cache,
        tokens: &[u32],
        images: &[ImageSpan],
    ) -> Result<Option<Self>> {
        if images.is_empty() {
            return Ok(None);
        }
        // The resident catalog admits all layers' F32 [experts] VL biases
        // together or none. Reject a text-only conversion before cache writes.
        weights.f32_state("blk.0.exp_probs_b_vl.bias")?;
        let marker = 129_264;
        #[cfg(test)]
        let marker = if matches!(shape, DeepSeek41Shape::SyntheticMain) {
            63
        } else {
            marker
        };
        let rows = tokens.len();
        let hidden = shape.hidden_dim();
        let mut chunk: Option<Self> = None;
        intersections(
            images,
            tokens,
            cache.position(),
            cache.plan().context(),
            hidden,
            marker,
            |range, source| {
                let input = match &mut chunk {
                    Some(input) => input,
                    None => chunk.insert(Self {
                        text: vec![true; rows],
                        mask: alloc_host_input(device, DType::U8, vec![1, rows], "text mask")?,
                        gathered: alloc_host_input(
                            device,
                            DType::F32,
                            vec![rows, 1, hidden],
                            "mixed embeddings",
                        )?,
                    }),
                };
                input.text[range.clone()].fill(false);
                let dest = input.gathered.as_logical_mut_slice::<f32>()?;
                source.convert_to_f32_slice(&mut dest[range.start * hidden..range.end * hidden]);
                Ok(())
            },
        )?;
        if let Some(input) = &mut chunk {
            input
                .mask
                .as_logical_mut_slice::<u8>()?
                .copy_from_slice(bytemuck::cast_slice(&input.text));
        }
        Ok(chunk)
    }
}

impl Encode<'_, '_> {
    pub(super) fn embed_target(
        &mut self,
        tokens: &[u32],
        image: Option<&ImageRows>,
    ) -> Result<MlxBuffer> {
        let Some(image) = image else {
            return self.embed(tokens);
        };
        // Lossless verifier embeddings are dense. Gather into only the text
        // gaps, leaving the host-authored projector rows untouched. Expand
        // the complete matrix into HC once, without a readback or extra fence.
        let hidden = self.shape.hidden_dim();
        let weight = self.weights.raw_matrix("token_embd.weight")?;
        let mut first = 0;
        for run in image.text.chunk_by(|a, b| a == b) {
            if run[0] {
                let mut ids = alloc_host_input(self.device, DType::U32, vec![run.len()], "text IDs")?;
                ids.as_logical_mut_slice::<u32>()?
                    .copy_from_slice(&tokens[first..first + run.len()]);
                let dest = image.gathered.slice_view(
                    (first * hidden * size_of::<f32>()) as u64,
                    run.len() * hidden,
                );
                self.session.barrier_between(&[weight, &ids], &[&dest]);
                embedding_gather_dense(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    weight,
                    &ids,
                    &dest,
                    &EmbeddingDenseParams {
                        vocab_size: self.cfg.vocab_size as usize,
                        embed_dim: hidden,
                        n_tokens: run.len(),
                    },
                )?;
            }
            first += run.len();
        }
        let state = alloc(
            self.device,
            DType::F32,
            vec![self.rows, DEEPSEEK_HC_MULT, hidden],
            "HC embeddings",
        )?;
        self.session.barrier_between(&[&image.gathered], &[&state]);
        dispatch_repeat_tiled_f32(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &image.gathered,
            &state,
            &RepeatTiledParams {
                seq: self.rows.try_into()?,
                hg: 1,
                h: DEEPSEEK_HC_MULT as u32,
                k: hidden as u32,
            },
        )?;
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: usize) -> ImageSpan {
        ImageSpan {
            start,
            embeddings: (0..8).map(|x| bf16::from_f32(x as f32)).collect(),
        }
    }

    #[test]
    fn clipped_images_use_absolute_source_rows_and_local_destinations() -> Result<()> {
        let images = [span(1), span(6)];
        let mut actual = Vec::new();
        intersections(&images, &[9, 9, 1, 9, 9, 9], 3, 10, 2, 9, |range, data| {
            actual.push((range, data.iter().map(|x| x.to_f32() as u8).collect::<Vec<_>>()));
            Ok(())
        })?;
        assert_eq!(actual, [(0..2, vec![4, 5, 6, 7]), (3..6, vec![0, 1, 2, 3, 4, 5])]);
        Ok(())
    }

    #[test]
    fn invalid_full_spans_and_unmatched_markers_fail_even_at_chunk_edges() {
        let rejected = |images: &[ImageSpan], token| {
            intersections(images, &[token], 0, 12, 2, 9, |_, _| Ok(())).is_err()
        };
        assert!(rejected(&[span(1), span(4)], 1));
        assert!(rejected(&[span(6), span(1)], 1));
        assert!(rejected(&[span(9)], 1));
        assert!(rejected(&[span(usize::MAX)], 1));
        assert!(rejected(&[span(0)], 1));
        assert!(rejected(&[span(1)], 9));
        let mut malformed = span(1);
        malformed.embeddings.push(bf16::ZERO);
        assert!(rejected(&[malformed], 1));
    }
}
