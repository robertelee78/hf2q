//! V4.1 shared attention publication. IDs are compressed-row numbers, not
//! addresses in a particular consumer's window/attention layout.

use std::borrow::Cow;

use super::*;
use crate::inference::models::deepseek4::cache::flash1017::{
    arena::{Candidates, Forward, IndexStep},
    storage::LayerBuffers,
};
use crate::inference::models::deepseek4::layer_plan::{LayerPlan, Source};
use crate::inference::models::deepseek4::Deepseek4Variant;
use mlx_native::ops::deepseek41_candidates::{
    dispatch_deepseek41_candidates, dispatch_deepseek41_masked_topk_into,
    dispatch_deepseek41_masked_topk_into_open, DeepSeek41CandidateLayout,
};
use mlx_native::ops::deepseek41_indexer::{
    deepseek41_indexer_topk_scratch_elements, dispatch_deepseek41_indexer_into_bf16,
    dispatch_deepseek41_indexer_into_served, dispatch_deepseek41_indexer_into_served_beside,
    dispatch_deepseek41_joint_publish,
    dispatch_deepseek41_long_publish, dispatch_deepseek41_served_index_gather,
    dispatch_deepseek41_served_index_radix, dispatch_deepseek41_served_index_scores,
    supports_deepseek41_joint_publish, supports_deepseek41_long_publish, DeepSeek41IndexerParams,
    ServedIndexQuery,
    DEEPSEEK41_INDEXER_HEADS as HEADS,
    DEEPSEEK41_INDEXER_HEAD_DIM as DIM, DEEPSEEK41_INDEXER_TOP_K as TOP_K,
};
use mlx_native::ops::{elementwise::scalar_mul_f32_with_precision, ActivationPrecision};

impl Encode<'_, '_> {
    pub(super) fn candidate_gather(&self, width: usize) -> bool {
        let Deepseek4Variant::V41Flash1017(extra) = &self.cfg.variant else {
            return false;
        };
        if self.served.is_none()
            || extra.candidate_block_size != 8
            || extra.candidate_top_k_blocks != 2048
        {
            return false;
        }
        // Short queries cannot amortize dense scoring. Wide prefill wins
        // with contiguous keys until the prefix spans two candidate windows.
        if self.rows <= 6 {
            width >= 2048 * 8 && self.device.name().starts_with("Apple M5")
        } else {
            width >= 2 * 2048 * 8 && mlx_native::tuned_m5(&self.device.name())
        }
    }

    pub(super) fn shared_attention(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        qr: &MlxBuffer,
        arena: &mut Forward<'_>,
        buffers: &LayerBuffers<'_>,
        deferred: Option<ServedIndexQuery<'_>>,
    ) -> Result<bool> {
        let route = self.cfg.layer_plans[layer];
        let LayerPlan::Flash1017 { attention, .. } = route else {
            anyhow::bail!("0731 layer in V4.1 shared attention");
        };
        let Some(plan) = attention else {
            return Ok(false);
        };
        // Every KV producer is also an index source. Other layers either
        // refresh just the selection or consume the previous publication.
        if plan.index != Source::Produce {
            return Ok(false);
        }
        let ratio = route.ratio();
        let end = self.start + self.rows;
        ensure!(
            buffers.compressed_rows == end / ratio as usize,
            "wrong V4.1 compressed prefix at layer {layer}"
        );
        if plan.kv == Source::Produce && self.floor.is_none() {
            self.publish_compressed_rows(layer, plan.compressor, x, arena, buffers)?;
        }
        // The arena suppresses this dispatch only when the *whole prefix*
        // has no completed group, not merely when this append has no pair.
        let mut projected = false;
        arena.publish_index(layer, |step| {
            let keys = tile(
                buffers.index.context("missing V4.1 index key history")?,
                0,
                [1, buffers.compressed_rows, DIM],
            )?;
            let q = self.linear(
                qr,
                &format!("blk.{layer}.indexer.attn_q_b.weight"),
                true,
                true,
            )?;
            let q = self.rotate(
                &q.with_shape(vec![self.rows, HEADS, DIM])?,
                &self.rotary.compressed,
                false,
            )?;
            let q = q.with_shape(vec![self.rows * HEADS, DIM])?;
            self.quant_bf16_in_place(
                &q,
                DeepSeek41ActivationFormat::Mxfp4E2m1E8m0Block32,
            )?;
            let weights =
                self.linear(x, &format!("blk.{layer}.indexer.proj.weight"), false, true)?;
            // Served keys and queries are BF16, but their head weighting
            // stays in F32 after the projected BF16 boundary.
            self.session.barrier_between(&[&weights], &[&weights]);
            scalar_mul_f32_with_precision(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &weights,
                &weights,
                weights.element_count(),
                if self.served.is_some() {
                    (DIM as f32).sqrt().recip() / (HEADS as f32).sqrt()
                } else {
                    ((DIM * HEADS) as f32).sqrt().recip()
                },
                if self.served.is_some() {
                    ActivationPrecision::F32
                } else {
                    ActivationPrecision::Bf16
                },
            )?;
            projected = self.select_index_tiles(&q, &keys, &weights, ratio, step, deferred)?;
            Ok(())
        })?;
        Ok(projected)
    }

    /// Whether the selection launched the deferred Q-B itself. Otherwise its
    /// last pass is left open for it where the two fit side by side.

    fn select_index_tiles(
        &mut self,
        query: &MlxBuffer,
        keys: &MlxBuffer,
        weights: &MlxBuffer,
        ratio: u32,
        step: IndexStep<'_>,
        deferred: Option<ServedIndexQuery<'_>>,
    ) -> Result<bool> {
        let Deepseek4Variant::V41Flash1017(extra) = &self.cfg.variant else {
            anyhow::bail!("missing V4.1 candidate geometry");
        };
        // Keep the full key prefix but bound both workspaces to one native
        // query tile. Candidate IDs, unlike the scores, outlive this layer.
        let capacity = self.rows.min(256);
        let width = keys.shape()[1];
        let start = self.start;
        let params = |first: usize, rows: usize| DeepSeek41IndexerParams {
            batch: 1,
            query_len: rows as u32,
            kv_len: width as u32,
            start_pos: (start + first) as u32,
            ratio,
            heads: HEADS as u32,
            head_dim: DIM as u32,
            top_k: TOP_K as u32,
            offset: 0,
        };
        // The source layer still scores every key. Later layers can select
        // directly in its candidate set, retaining the original causal IDs.
        if let Some(Candidates::Reuse(mask)) = &step.candidates {
            if self.candidate_gather(width) {
                let scratch = alloc(
                    self.device,
                    DType::F32,
                    vec![1, capacity, 2048 * 8],
                    "V4.1 candidate scores",
                )?;
                for first in (0..self.rows).step_by(capacity) {
                    let rows = capacity.min(self.rows - first);
                    let q = tile(query, first, [1, rows, HEADS, DIM])?;
                    let weights = tile(weights, first, [1, rows, HEADS])?;
                    let mask = tile(mask, first, [1, rows, 2048])?;
                    let ids = tile(step.top_k, first, [1, rows, TOP_K])?;
                    let scores = tile(&scratch, 0, [1, rows, 2048 * 8])?;
                    self.session
                        .barrier_between(&[&q, keys, &weights, &mask], &[&scores, &ids]);
                    let gather = if deferred.is_some() {
                        mlx_native::ops::deepseek41_indexer::dispatch_deepseek41_served_index_gather_open
                    } else {
                        dispatch_deepseek41_served_index_gather
                    };
                    gather(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        &q,
                        keys,
                        &weights,
                        &mask,
                        &scores,
                        &ids,
                        &params(first, rows),
                    )
                    .context("V4.1 candidate-only index selection")?;
                }
                return Ok(false);
            }
        }
        // Radix selection uses no merge banks. Spend those words on a
        // second score tile only if every original tile used bulk arithmetic.
        // In particular, absorbing a 1..=6 row tail changes head reduction order.
        let grouped = self.served.is_some()
            && matches!(self.shape, DeepSeek41Shape::Main)
            && step.candidates.is_none()
            && self.rows >= 512
            && !(1..128).contains(&(self.rows % 256))
            && mlx_native::tuned_m5(&self.device.name());
        let capacity = if grouped { 512 } else { capacity };
        let scores = alloc(
            self.device,
            DType::F32,
            vec![1, capacity, width],
            "V4.1 index scores",
        )?;
        if let Some(Candidates::Produce(mask)) = &step.candidates {
            let p = params(0, self.rows);
            if self.served.is_some()
                && extra.candidate_block_size == 8
                && extra.candidate_top_k_blocks == 2048
                && supports_deepseek41_joint_publish(self.device, &p)
            {
                let q = tile(query, 0, [1, 1, HEADS, DIM])?;
                let weights = tile(weights, 0, [1, 1, HEADS])?;
                let ids = tile(step.top_k, 0, [1, 1, TOP_K])?;
                let mask = tile(mask, 0, [1, 1, 2048])?;
                self.session
                    .barrier_between(&[&q, keys, &weights], &[&scores, &ids, &mask]);
                let publish = if deferred.is_some() {
                    mlx_native::ops::deepseek41_indexer::dispatch_deepseek41_joint_publish_open
                } else {
                    dispatch_deepseek41_joint_publish
                };
                publish(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &q,
                    keys,
                    &weights,
                    &scores,
                    &ids,
                    &mask,
                    &p,
                )?;
                return Ok(false);
            }
        }
        let banks = if grouped {
            None
        } else {
            let width = deepseek41_indexer_topk_scratch_elements(1, 1, width)?;
            Some(alloc(
                self.device,
                DType::I32,
                vec![1, capacity, width],
                "V4.1 top-k merge banks",
            )?)
        };
        let mut projected = false;
        for first in (0..self.rows).step_by(capacity) {
            let rows = capacity.min(self.rows - first);
            let params = params(first, rows);
            let q = tile(query, first, [1, rows, HEADS, DIM])?;
            let weights = tile(weights, first, [1, rows, HEADS])?;
            let scores = tile(&scores, 0, [1, rows, width])?;
            let ids = tile(step.top_k, first, [1, rows, TOP_K])?;
            let Some(banks) = &banks else {
                self.session
                    .barrier_between(&[&q, keys, &weights], &[&scores, &ids]);
                dispatch_deepseek41_served_index_radix(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &q,
                    keys,
                    &weights,
                    &scores,
                    &ids,
                    TOP_K,
                    0,
                    &params,
                )?;
                continue;
            };
            let banks = tile(banks, 0, [1, rows, banks.shape()[2]])?;
            if let Some(Candidates::Produce(mask)) = &step.candidates {
                if self.served.is_some()
                    && self.rows == rows
                    && extra.candidate_block_size == 8
                    && extra.candidate_top_k_blocks == 2048
                    // Use the 17–32 chunk schedule only. At 128K the GPU
                    // saving did not transfer to trained verification time.
                    && width > 524_288
                    && supports_deepseek41_long_publish(self.device, &params)
                {
                    let mask = tile(mask, 0, [1, rows, 2048])?;
                    self.session
                        .barrier_between(&[&q, keys, &weights], &[&scores, &banks, &ids, &mask]);
                    dispatch_deepseek41_long_publish(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        &q,
                        keys,
                        &weights,
                        &scores,
                        &banks,
                        &ids,
                        &mask,
                        &params,
                    )?;
                    return Ok(false);
                }
            }
            if self.served.is_some()
                && rows <= 6
                && matches!(step.candidates, Some(Candidates::Reuse(_)))
            {
                // The masked selection below ranks these scores itself.
                self.session
                    .barrier_between(&[&q, keys, &weights], &[&scores]);
                dispatch_deepseek41_served_index_scores(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &q,
                    keys,
                    &weights,
                    &scores,
                    &params,
                )?;
            } else {
                self.session
                    .barrier_between(&[&q, keys, &weights], &[&scores, &banks, &ids]);
                if let Some(main) = deferred.filter(|_| self.served.is_some() && self.rows == 1) {
                    // Several passes rank these scores. Q-B rides with the
                    // first, which has the most groups of its own.
                    dispatch_deepseek41_indexer_into_served_beside(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        &q,
                        keys,
                        &weights,
                        &scores,
                        &banks,
                        &ids,
                        TOP_K,
                        0,
                        &params,
                        main,
                    )?;
                    projected = true;
                } else {
                    let score = if self.served.is_some() {
                        dispatch_deepseek41_indexer_into_served
                    } else {
                        dispatch_deepseek41_indexer_into_bf16
                    };
                    score(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        &q,
                        keys,
                        &weights,
                        &scores,
                        &banks,
                        &ids,
                        TOP_K,
                        0,
                        &params,
                    )?;
                }
            }

            let Some(candidates) = &step.candidates else {
                continue;
            };
            let layout = DeepSeek41CandidateLayout::new(
                &params,
                extra.candidate_block_size,
                extra.candidate_top_k_blocks,
            )?;
            match candidates {
                Candidates::Produce(mask) => {
                    let mask = tile(mask, first, layout.candidates_shape())?;
                    // The indexer retains the scores but has finished with
                    // both merge banks. Together they hold at least `width`
                    // words per query, enough for all the F32 block maxima.
                    let scratch = banks.view_dtype(DType::F32)?;
                    let maxima = tile(&scratch, 0, layout.block_scores_shape())?;
                    self.session.barrier_between(&[&scores], &[&maxima, &mask]);
                    dispatch_deepseek41_candidates(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        &scores,
                        &maxima,
                        &mask,
                        layout,
                    )?;
                }
                Candidates::Reuse(mask) => {
                    let mask = tile(mask, first, layout.candidates_shape())?;
                    // Select among this layer's candidates, in place of any
                    // unmasked result. Reachable -inf entries can still win ties.
                    self.session.barrier_between(&[&scores, &mask], &[&ids]);
                    let select = if deferred.is_some() && self.rows == rows {
                        dispatch_deepseek41_masked_topk_into_open
                    } else {
                        dispatch_deepseek41_masked_topk_into
                    };
                    select(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        &scores,
                        &mask,
                        &ids,
                        TOP_K,
                        0,
                        layout,
                    )?;
                }
            }
        }
        Ok(projected)
    }
}

/// Exact logical span required by the native indexer and candidate kernels.
/// `shape` is [1, rows, ...] even for inputs that were projected as matrices.
fn tile<const N: usize>(
    buffer: &MlxBuffer,
    first: usize,
    shape: [usize; N],
) -> Result<Cow<'_, MlxBuffer>> {
    let stride = shape[2..].iter().product::<usize>();
    let count = shape[1] * stride;
    let bytes = buffer.dtype().size_of();
    if first == 0 && buffer.shape() == shape && buffer.data_byte_len() == count * bytes {
        return Ok(Cow::Borrowed(buffer));
    }
    ensure!(
        first * stride + count <= buffer.element_count(),
        "V4.1 index tile exceeds its plane"
    );
    Ok(Cow::Owned(
        buffer
            .slice_view((first * stride * bytes) as u64, count)
            .with_shape(shape.to_vec())?,
    ))
}
