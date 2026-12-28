//! Cross-layer scratch for one V4.1 slot. Only the current append lives here;
//! already committed compressed rows and keys live in the source slabs.

use std::borrow::Cow;

use anyhow::{bail, ensure, Context, Result};
use mlx_native::ops::deepseek41_compressor::DEEPSEEK41_COMPRESS_RATIO;
use mlx_native::ops::deepseek41_indexer::{
    DEEPSEEK41_INDEXER_HEADS, DEEPSEEK41_INDEXER_HEAD_DIM, DEEPSEEK41_INDEXER_TOP_K,
};
use mlx_native::ops::deepseek_hyper_connection::DEEPSEEK_HC_MULT;
use mlx_native::ops::deepseek_sparse_attention::DEEPSEEK_SPARSE_HEAD_DIM;
use mlx_native::{DType, MlxBuffer, MlxDevice};

use crate::inference::models::deepseek4::cache_buffers::validate_request;
use crate::inference::models::deepseek4::forward_support::alloc_persistent;
use crate::inference::models::deepseek4::layer_plan::{
    Compressor1017, LayerPlan, SharedAttention, Source,
};
use crate::inference::models::deepseek4::{Deepseek4Config, Deepseek4Variant};

/// Allocate once per independently executing slot, never from a layer pool.
/// One pair of KV/key buffers and one top-k buffer are sufficient: the next
/// producer runs after the last reader. The candidate list lives longer.
pub struct ForwardArena {
    plans: Box<[Option<SharedAttention>]>,
    context: usize,
    block_size: usize,
    attention_mix: MlxBuffer,
    ffn_mix: MlxBuffer,
    steering: [MlxBuffer; 2],
    compressed: MlxBuffer,
    keys: MlxBuffer,
    top_k: MlxBuffer,
    candidates: MlxBuffer,
}

impl ForwardArena {
    /// `rows` bounds queries per transaction, `context` bounds its absolute end.
    pub fn allocate(
        device: &MlxDevice,
        config: &Deepseek4Config,
        rows: usize,
        context: usize,
    ) -> Result<Self> {
        let Deepseek4Variant::V41Flash1017(extra) = &config.variant else {
            bail!("V4.1 forward arena requires a 1017 config");
        };
        validate_request(config, context)?;
        ensure!(
            rows > 0 && rows <= context && context <= i32::MAX as usize,
            "invalid V4.1 arena capacity: {rows} queries, context {context}"
        );
        ensure!(
            config.num_hidden_layers > 0
                && config.hyper_connection_count as usize == DEEPSEEK_HC_MULT
                && config.num_key_value_heads == 1
                && config.head_dim as usize == DEEPSEEK_SPARSE_HEAD_DIM
                && config.index_num_heads as usize == DEEPSEEK41_INDEXER_HEADS
                && config.index_head_dim as usize == DEEPSEEK41_INDEXER_HEAD_DIM
                && config.index_top_k as usize == DEEPSEEK41_INDEXER_TOP_K,
            "unsupported V4.1 forward arena geometry"
        );
        let plans = config
            .layer_plans
            .iter()
            .map(|&plan| match plan {
                LayerPlan::Flash1017 { attention, .. } => Ok(attention),
                LayerPlan::Flash0731(_) => bail!("0731 layer in V4.1 forward arena"),
            })
            .collect::<Result<Box<[_]>>>()?;

        // Native compact masks are position-ordered I32 block IDs, padded
        // with -1, not dense booleans. Scores and block maxima are tile-local.
        let block_size = extra.candidate_block_size as usize;
        let picks = extra.candidate_top_k_blocks as usize;
        ensure!(
            matches!(block_size, 2 | 8) && (1..=2048).contains(&picks),
            "invalid V4.1 candidate block geometry"
        );
        let blocks = context.div_ceil(block_size).min(picks);
        // Preflight the widest retained plane before allocating even the
        // smaller mixes. A score grid need only fit one query tile at a time.
        let widest = blocks
            .max(DEEPSEEK_SPARSE_HEAD_DIM)
            .max(DEEPSEEK41_INDEXER_TOP_K);
        ensure!(
            rows.checked_mul(widest)
                .is_some_and(|n| u32::try_from(n).is_ok()),
            "V4.1 arena extent exceeds Metal indexing"
        );
        let mix = |name| alloc_persistent(device, DType::F32, vec![rows, DEEPSEEK_HC_MULT], name);
        let coeff = |name| alloc_persistent(device, DType::F32, vec![rows], name);
        let plane =
            |dtype, width, name| alloc_persistent(device, dtype, vec![1, rows, width], name);
        Ok(Self {
            plans,
            context,
            block_size,
            attention_mix: mix("attention pre-mix")?,
            ffn_mix: mix("FFN pre-mix")?,
            steering: [coeff("steering after a layer")?, coeff("steering within a layer")?],
            compressed: plane(DType::BF16, DEEPSEEK_SPARSE_HEAD_DIM, "compressed rows")?,
            keys: plane(DType::BF16, DEEPSEEK41_INDEXER_HEAD_DIM, "index keys")?,
            top_k: plane(DType::I32, DEEPSEEK41_INDEXER_TOP_K, "top-k IDs")?,
            candidates: plane(DType::I32, blocks, "candidate blocks")?,
        })
    }
    pub(crate) fn reset_mix(mix: &mut MlxBuffer, rows: usize) -> Result<()> {
        let lanes = DEEPSEEK_HC_MULT;
        for row in mix.as_mut_slice::<f32>()?[..rows * lanes].chunks_exact_mut(lanes) {
            row.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
        Ok(())
    }


    /// Start a fresh publication scope. The previous submission, including
    /// any work encoded before an error, must have settled before reuse. The
    /// first attention consumes identity; subsequent ones consume the last FFN.
    pub fn begin_forward(&mut self, start: usize, rows: usize) -> Result<Forward<'_>> {
        self.bind(start, rows, None)
    }

    // Restore only ownership metadata. All image views are rebound to this
    // slot and the HC mix from the preceding FFN must not be reset.
    pub(crate) fn resume_forward(
        &mut self,
        start: usize,
        rows: usize,
        cursor: Cursor,
    ) -> Result<Forward<'_>> {
        self.bind(start, rows, Some(cursor))
    }

    fn bind(&mut self, start: usize, rows: usize, resume: Option<Cursor>) -> Result<Forward<'_>> {
        let end = start
            .checked_add(rows)
            .context("V4.1 forward end overflow")?;
        ensure!(
            rows > 0 && rows <= self.ffn_mix.shape()[0] && end <= self.context,
            "V4.1 forward {start}..{end} exceeds arena capacity"
        );
        let lanes = DEEPSEEK_HC_MULT;
        if resume.is_none() {
            Self::reset_mix(&mut self.ffn_mix, rows)?;
        }
        let cursor = resume.unwrap_or_default();
        let completed = end / DEEPSEEK41_COMPRESS_RATIO;
        let appended = completed - start / DEEPSEEK41_COMPRESS_RATIO;
        let blocks = end
            .div_ceil(self.block_size)
            .min(self.candidates.shape()[2]);
        Ok(Forward {
            plans: &self.plans,
            layer: cursor.layer,
            in_attention: false,
            attention_mix: prefix(&self.attention_mix, &[rows, lanes])?,
            ffn_mix: prefix(&self.ffn_mix, &[rows, lanes])?,
            steering: [prefix(&self.steering[0], &[rows])?, prefix(&self.steering[1], &[rows])?],
            gated: self.row_views(appended)?,
            projection: self.row_views(rows)?,
            has_gated_history: completed != 0,
            top_k: prefix(&self.top_k, &[1, rows, DEEPSEEK41_INDEXER_TOP_K])?,
            candidates: prefix(&self.candidates, &[1, rows, blocks])?,
            #[cfg(test)]
            replay_committed: false,
            verified: None,
            kv_owner: cursor.kv_owner,
            index_owner: cursor.index_owner,
            candidate_owner: cursor.candidate_owner,
        })
    }

    fn row_views(&self, count: usize) -> Result<RowViews<'_>> {
        // Native gated compression advances state and writes one dummy output
        // when no pair completes. Never expose that output as a shared row.
        Ok(RowViews {
            compressed: prefix(
                &self.compressed,
                &[1, count.max(1), DEEPSEEK_SPARSE_HEAD_DIM],
            )?,
            keys: (count != 0)
                .then(|| prefix(&self.keys, &[1, count, DEEPSEEK41_INDEXER_HEAD_DIM]))
                .transpose()?,
        })
    }
}

// A smaller forward needs an exact logical extent (not just new shape metadata).
// Full-sized tensors borrow their original handles, with no per-layer views.
fn prefix<'a>(buffer: &'a MlxBuffer, shape: &[usize]) -> Result<Cow<'a, MlxBuffer>> {
    if buffer.shape() == shape {
        return Ok(Cow::Borrowed(buffer));
    }
    let count = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .context("V4.1 forward shape overflow")?;
    ensure!(count <= buffer.element_count(), "V4.1 arena view too large");
    Ok(Cow::Owned(
        buffer.slice_view(0, count).with_shape(shape.to_vec())?,
    ))
}

struct RowViews<'a> {
    compressed: Cow<'a, MlxBuffer>,
    keys: Option<Cow<'a, MlxBuffer>>,
}

/// Newly completed BF16 rows, not a copy of the historical prefix.
pub struct SharedRows<'a> {
    pub compressed: &'a MlxBuffer,
    pub index_keys: &'a MlxBuffer,
}

pub enum Candidates<'a> {
    /// Write block IDs from the source scores. Do not mask this layer's top-k.
    Produce(&'a MlxBuffer),
    /// Read the source list while selecting from this layer's own scores.
    Reuse(&'a MlxBuffer),
}

/// Indexer bindings for one source. Top-k and candidate production share
/// a publication boundary so the same score tile can feed both operations.
pub struct IndexStep<'a> {
    pub new_rows: Option<SharedRows<'a>>,
    pub candidates: Option<Candidates<'a>>,
    /// I32 [1, queries, 512], including the native -1 padding.
    pub top_k: &'a MlxBuffer,
}

/// Exclusive forward lease. Encode producers and consumers in execution order
/// with the required Metal barriers. A producer must overwrite its entire
/// logical output before returning success. Never retain cloned bindings past
/// their use; publication records successful encoding, not GPU completion.
pub struct Forward<'a> {
    plans: &'a [Option<SharedAttention>],
    layer: usize,
    in_attention: bool,
    attention_mix: Cow<'a, MlxBuffer>,
    ffn_mix: Cow<'a, MlxBuffer>,
    steering: [Cow<'a, MlxBuffer>; 2],
    gated: RowViews<'a>,
    projection: RowViews<'a>,
    has_gated_history: bool,
    top_k: Cow<'a, MlxBuffer>,
    candidates: Cow<'a, MlxBuffer>,
    #[cfg(test)]
    pub(crate) replay_committed: bool,
    pub(crate) verified: Option<&'a mut super::VerifiedPools>,
    kv_owner: Option<(usize, Compressor1017)>,
    index_owner: Option<usize>,
    candidate_owner: Option<usize>,
}

fn owner(source: Source, layer: usize) -> usize {
    match source {
        Source::Produce => layer,
        Source::Reuse(id) => id as usize,
    }
}

#[derive(Default)]
pub(crate) struct Cursor {
    pub(crate) layer: usize,
    kv_owner: Option<(usize, Compressor1017)>,
    index_owner: Option<usize>,
    candidate_owner: Option<usize>,
}

impl Forward<'_> {
    pub(crate) fn park(self) -> Result<Cursor> {
        ensure!(
            !self.in_attention && self.verified.is_none(),
            "cannot park an unfinished layer or verifier"
        );
        Ok(Cursor {
            layer: self.layer,
            kv_owner: self.kv_owner,
            index_owner: self.index_owner,
            candidate_owner: self.candidate_owner,
        })
    }

    fn check_attention(&self, layer: usize) -> Result<()> {
        ensure!(
            layer == self.layer && layer < self.plans.len() && !self.in_attention,
            "out-of-order V4.1 attention pre-mix at layer {layer}"
        );
        Ok(())
    }

    fn check_ffn(&self, layer: usize) -> Result<()> {
        ensure!(
            self.in_attention && self.layer == layer,
            "out-of-order V4.1 FFN pre-mix at layer {layer}"
        );
        if self.plans[layer].is_some() {
            self.shared_rows(layer)?;
            self.top_k(layer)?;
        }
        Ok(())
    }

    /// In a packed layer the two HC mixes live in cohort-wide matrices.
    /// Only the attention publications advance through this lane's arena.
    pub(crate) fn packed_attention(
        &mut self,
        layer: usize,
        encode: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.check_attention(layer)?;
        self.in_attention = true;
        encode(self)?;
        self.check_ffn(layer)?;
        self.in_attention = false;
        self.layer += 1;
        Ok(())
    }

    /// A steered prompt's coefficient per row, for the stream after the last
    /// layer and for the one between attention and FFN. As the pre-mix, they
    /// belong to the stream and outlive its layer.
    pub(crate) fn steering(&self) -> [MlxBuffer; 2] {
        self.steering.each_ref().map(|coeff| MlxBuffer::clone(coeff))
    }

    /// Begin the layer. Collapse with the first binding and write the next
    /// sublayer's F32 pre-mix into the second, disjoint binding.
    pub fn attention_pre_mix<T>(
        &mut self,
        layer: usize,
        encode: impl FnOnce(&MlxBuffer, &MlxBuffer) -> Result<T>,
    ) -> Result<T> {
        self.check_attention(layer)?;
        let result = encode(&self.ffn_mix, &self.attention_mix)?;
        self.in_attention = true;
        Ok(result)
    }

    /// Re-enter the final producer with its global KV already published.
    /// Preserve the preceding FFN mix and any reusable candidate masks at
    /// exactly the positions retained by the decoder.
    pub(crate) fn replay_window(&mut self, keep: usize) -> Result<()> {
        ensure!(
            self.in_attention && self.kv_owner == Some((self.layer, Compressor1017::Projection)),
            "CED requires a published ratio-one source"
        );
        let rows = self.ffn_mix.shape()[0];
        ensure!(keep > 0 && keep <= rows, "invalid CED window");
        for (buf, axis) in [
            (&mut self.attention_mix, 0),
            (&mut self.ffn_mix, 0),
            (&mut self.top_k, 1),
            (&mut self.candidates, 1),
        ] {
            let stride = buf.element_count() / rows;
            let mut shape = buf.shape().to_vec();
            shape[axis] = keep;
            let offset = (rows - keep) * stride * buf.dtype().size_of();
            *buf = Cow::Owned(
                buf.slice_view(offset as u64, keep * stride)
                    .with_shape(shape)?,
            );
        }
        self.in_attention = false;
        Ok(())
    }

    fn attention(&self, layer: usize) -> Result<SharedAttention> {
        ensure!(
            self.in_attention && self.layer == layer,
            "inactive V4.1 attention layer {layer}"
        );
        self.plans[layer].context("window-only layer has no shared attention")
    }

    fn views(&self, compressor: Compressor1017) -> &RowViews<'_> {
        match compressor {
            Compressor1017::Gated => &self.gated,
            Compressor1017::Projection => &self.projection,
        }
    }

    /// Write compressed rows and their derived index keys together. If no
    /// pair completes, only the compressor's one-row output binding is present.
    pub fn publish_rows(
        &mut self,
        layer: usize,
        encode: impl FnOnce(&MlxBuffer, Option<&MlxBuffer>) -> Result<()>,
    ) -> Result<()> {
        let plan = self.attention(layer)?;
        ensure!(
            plan.kv == Source::Produce && self.kv_owner != Some((layer, plan.compressor)),
            "not a fresh V4.1 KV producer at layer {layer}"
        );
        let views = self.views(plan.compressor);
        encode(&views.compressed, views.keys.as_deref())?;
        self.kv_owner = Some((layer, plan.compressor));
        Ok(())
    }

    pub fn shared_rows(&self, layer: usize) -> Result<Option<SharedRows<'_>>> {
        let plan = self.attention(layer)?;
        // Only the trained teacher can replay an explicitly observed sliced
        // prefix. The cache owns the global rows; this pass publishes none.
        #[cfg(test)]
        if self.replay_committed {
            return Ok(None);
        }
        ensure!(
            self.kv_owner == Some((owner(plan.kv, layer), plan.compressor)),
            "V4.1 KV rows not published for layer {layer}"
        );
        let views = self.views(plan.compressor);
        Ok(views.keys.as_deref().map(|index_keys| SharedRows {
            compressed: &views.compressed,
            index_keys,
        }))
    }

    fn has_keys(&self, plan: SharedAttention) -> bool {
        plan.compressor == Compressor1017::Projection || self.has_gated_history
    }

    /// Publish IDs and (only on the candidate source) the compact mask. With
    /// no complete group in the entire prefix there is no indexer dispatch.
    pub fn publish_index(
        &mut self,
        layer: usize,
        encode: impl FnOnce(IndexStep<'_>) -> Result<()>,
    ) -> Result<()> {
        let plan = self.attention(layer)?;
        ensure!(
            plan.index == Source::Produce && self.index_owner != Some(layer),
            "not a fresh V4.1 index producer at layer {layer}"
        );
        let new_rows = self.shared_rows(layer)?;
        let candidates = match plan.candidates {
            None => None,
            Some(Source::Produce) => Some(Candidates::Produce(&self.candidates)),
            Some(Source::Reuse(source)) => {
                ensure!(
                    self.candidate_owner == Some(source as usize),
                    "V4.1 candidate mask not published for layer {layer}"
                );
                Some(Candidates::Reuse(&self.candidates))
            }
        };
        if self.has_keys(plan) {
            encode(IndexStep {
                new_rows,
                candidates,
                top_k: &self.top_k,
            })?;
            if plan.candidates == Some(Source::Produce) {
                self.candidate_owner = Some(layer);
            }
        }
        self.index_owner = Some(layer);
        Ok(())
    }

    pub fn top_k(&self, layer: usize) -> Result<Option<&MlxBuffer>> {
        let plan = self.attention(layer)?;
        ensure!(
            self.index_owner == Some(owner(plan.index, layer)),
            "V4.1 top-k not published for layer {layer}"
        );
        Ok(self.has_keys(plan).then_some(&self.top_k))
    }

    /// Finish attention, consuming its mix and producing the next layer's
    /// input (or the output head's mix on the last layer).
    pub fn ffn_pre_mix<T>(
        &mut self,
        layer: usize,
        encode: impl FnOnce(&MlxBuffer, &MlxBuffer) -> Result<T>,
    ) -> Result<T> {
        self.check_ffn(layer)?;
        let result = encode(&self.attention_mix, &self.ffn_mix)?;
        self.in_attention = false;
        self.layer += 1;
        Ok(result)
    }

    pub fn head_pre_mix(&self) -> Result<&MlxBuffer> {
        ensure!(
            self.layer == self.plans.len(),
            "V4.1 head pre-mix not ready"
        );
        Ok(&self.ffn_mix)
    }
}

#[cfg(test)]
mod tests;
