//! Full-forward attention uses the same chronological slots in every route.
//! Preserve the old ring until *all* queries have read their causal windows.

mod packed;

use super::super::cache::flash1017::{arena::Forward, storage::LayerBuffers};
use super::*;
use mlx_native::ops::deepseek41_attention::{
    dispatch_deepseek41_attention, dispatch_deepseek41_rotate,
    dispatch_deepseek41_rotate_tail_in_place, DeepSeek41AttentionParams,
};
use mlx_native::ops::deepseek41_decode::{
    dispatch_deepseek41_decode_with_bank, DeepSeek41DecodePolicy,
};
use mlx_native::ops::deepseek41_indexer::DEEPSEEK41_INDEXER_TOP_K as TOP_K;
use mlx_native::ops::deepseek41_prefill::{
    dispatch_deepseek41_prefill_with_bank, DeepSeek41PrefillRoute,
};
use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_grouped_bf16;
use mlx_native::ops::deepseek41_served_dense::dispatch_deepseek41_served_dense_bf16;
use mlx_native::ops::deepseek41_served_linear::DeepSeek41DecodeWeights;
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy;
use mlx_native::ops::transpose::permute_021_f32;

pub(super) struct QueryWindow<'a> {
    pub(super) qr: MlxBuffer,
    pub(super) q: MlxBuffer,
    pub(super) window: MlxBuffer,
    pub(super) pending: Option<&'a DeepSeek41DecodeWeights>,
}

pub(super) const HEADS: usize = 64;
pub(super) const DIM: usize = 512;
const WINDOW: usize = 128;
const FP8: DeepSeek41ActivationFormat = DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32;

pub(super) struct Rotary {
    pub(super) pairs: Option<MlxBuffer>,
    pub(super) base: MlxBuffer,
    pub(super) compressed: MlxBuffer,
}

impl Rotary {
    pub(super) fn new(
        device: &MlxDevice,
        cfg: &Deepseek4Config,
        start: usize,
        rows: usize,
    ) -> Result<Self> {
        let frequencies = |context, theta| {
            super::super::rope::yarn_frequencies(
                cfg.rope_head_dim as usize,
                context,
                theta,
                cfg.rope_factor,
                cfg.yarn_beta_fast,
                cfg.yarn_beta_slow,
            )
        };
        let base = frequencies(0, cfg.rope_theta)?;
        let compressed = frequencies(
            cfg.original_context_length as usize,
            cfg.compress_rope_theta,
        )?;
        let end = start + rows;
        let phases = |freq: &[f32], ratio: usize| -> Result<MlxBuffer> {
            let first = start / ratio;
            let tail = 2 * freq.len();
            let mut out = alloc(
                device,
                DType::F32,
                vec![end / ratio - first, tail],
                "V4.1 phases",
            )?;
            for (i, row) in out
                .as_mut_slice::<f32>()?
                .chunks_exact_mut(tail)
                .enumerate()
            {
                let position = u32::try_from((first + i) * ratio)? as f32;
                for (pair, &frequency) in row.chunks_exact_mut(2).zip(freq) {
                    let (s, c) = (position * frequency).sin_cos();
                    pair.copy_from_slice(&[c, s]);
                }
            }
            Ok(out)
        };
        Ok(Self {
            base: phases(&base, 1)?,
            compressed: phases(&compressed, 1)?,
            pairs: (end / 2 != start / 2)
                .then(|| phases(&compressed, 2))
                .transpose()?,
        })
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static WIDEN_SUFFIX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn vector_output_tail(rows: usize) -> bool {
    rows < 1024 && (1..=17).contains(&(rows % SPAN))
}

impl<'a> Encode<'a, '_> {
    fn compact_attention(&self) -> bool {
        #[cfg(test)]
        if trace::capturing() || (self.rows < 2048 && WIDEN_SUFFIX.get()) {
            return false;
        }
        self.rows >= 32
            && self.served.is_some()
            && matches!(self.weights, GraphWeights::Target(_))
            && matches!(self.shape, DeepSeek41Shape::Main)
            && (self.rows >= 2048 || self.device.name() == "Apple M5 Ultra")
    }

    /// The forms of the normalized rows that attention reads. Index and
    /// compressor projections take F32, the packed Q-A and KV take BF16.
    pub(super) fn attention_forms(&self, layer: usize) -> Result<(bool, bool)> {
        use crate::inference::models::deepseek4::layer_plan::{LayerPlan, Source};
        if !self.compact_attention() {
            return Ok((true, false));
        }
        let mut packed = true;
        for op in ["q_a", "kv"] {
            let (weight, source) = self
                .weights
                .projection_ref(&format!("blk.{layer}.attn_{op}.weight"))?;
            packed &= source == mlx_native::GgmlType::F32 && weight.buffer.dtype() == DType::BF16;
        }
        let produces = matches!(
            self.cfg.layer_plans[layer],
            LayerPlan::Flash1017 { attention: Some(plan), .. } if plan.index == Source::Produce
        );
        Ok((produces || !packed, packed))
    }

    pub(super) fn attention_phases(&self, layer: usize) -> &'a MlxBuffer {
        if self.cfg.layer_plans[layer].ratio() != 0 {
            &self.rotary.compressed
        } else {
            &self.rotary.base
        }
    }

    pub(super) fn rotate(
        &mut self,
        x: &MlxBuffer,
        phases: &MlxBuffer,
        inverse: bool,
    ) -> Result<MlxBuffer> {
        let [rows, heads, dim] = *x.shape() else {
            anyhow::bail!("expected V4.1 [rows,heads,dim]")
        };
        let input = x.with_shape(vec![1, rows, heads, dim])?;
        let output = alloc(
            self.device,
            DType::BF16,
            input.shape().to_vec(),
            "V4.1 rotated heads",
        )?;
        self.rotate_into(&input, phases, &output, inverse)?;
        Ok(output)
    }

    pub(super) fn rotate_into(
        &mut self,
        input: &MlxBuffer,
        phases: &MlxBuffer,
        output: &MlxBuffer,
        inverse: bool,
    ) -> Result<()> {
        self.session.barrier_between(&[input, phases], &[output]);
        dispatch_deepseek41_rotate(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            input,
            phases,
            output,
            inverse,
        )?;
        Ok(())
    }

    pub(super) fn attention(
        &mut self,
        layer: usize,
        mut input: linear::ProjectionInput<'_>,
        arena: &mut Forward<'_>,
        buffers: &LayerBuffers<'_>,
        flash: bool,
        expansion: &mut Option<hc::Expansion<'_>>,
    ) -> Result<MlxBuffer> {
        let x = input.source();
        let phases = self.attention_phases(layer);
        let heads = match self.packed_heads(layer, x, phases)? {
            Some(heads) => heads,
            None => {
                let (qr, q, window) = self.query_window(layer, &mut input, phases)?;
                QueryWindow {
                    qr,
                    q,
                    window,
                    pending: None,
                }
            }
        };
        let output = alloc(
            self.device,
            // Inverse rotation already rounds to BF16. Keep those bits
            // through grouped A, except when its tail needs the vector fold.
            if self.served.is_none()
                || (self.compact_attention()
                    && (self.cfg.output_groups, self.cfg.o_lora_rank) == (8, 1024)
                    && !vector_output_tail(self.rows))
            {
                DType::BF16
            } else {
                DType::F32
            },
            heads.q.shape().to_vec(),
            "V4.1 attention output",
        )?;
        self.attention_heads(layer, x, arena, buffers, flash, heads, &output)?;
        self.attention_output(layer, &output, phases, expansion)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_heads(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        arena: &mut Forward<'_>,
        buffers: &LayerBuffers<'_>,
        flash: bool,
        heads: QueryWindow<'_>,
        output: &MlxBuffer,
    ) -> Result<()> {
        let QueryWindow {
            qr,
            q,
            window,
            pending,
        } = heads;
        let ratio = self.cfg.layer_plans[layer].ratio();
        let compressed = ratio != 0;
        let phases = self.attention_phases(layer);
        if let Some(cut) = buffers.cut {
            // Preserve the encoder keys just outside the final ring.
            let count = cut.windows.shape()[1];
            let offset = ((self.rows - WINDOW - count) * DIM * 2) as u64;
            let older = window.slice_view(offset, count * DIM);
            self.session.barrier_between(&[&older], &[&cut.windows]);
            dispatch_kv_cache_copy(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &older,
                &cut.windows,
                (count * layer) as u32,
                DIM as u32,
                count as u32,
                (cut.windows.element_count() / DIM) as u32,
                false,
            )?;
        }
        for point in buffers.captures {
            // The encoder keys that a restore at this point needs in its ring,
            // as far as they are in this append.
            let end = point.position - self.start;
            let count = end.min(WINDOW);
            let rows = window.slice_view(((end - count) * DIM * 2) as u64, count * DIM);
            self.session.barrier_between(&[&rows], &[&point.windows]);
            dispatch_kv_cache_copy(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &rows,
                &point.windows,
                (WINDOW * (layer + 1) - count) as u32,
                DIM as u32,
                count as u32,
                (point.windows.element_count() / DIM) as u32,
                false,
            )?;
        }
        self.shared_attention(layer, x, &qr, arena, buffers, pending.is_some())?;
        if let Some(qb) = pending {
            // Selection reads the index query, not the main heads. The
            // projection's final barrier publishes both before attention.
            mlx_native::ops::deepseek41_served_linear::query::project_after_index(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &qr,
                phases,
                qb,
                &q,
            )?;
        }
        let top_k = if compressed {
            arena.top_k(layer)?
        } else {
            None
        };
        let sinks = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_sinks.weight"))?;
        let scores = (!flash && self.served.is_none())
            .then(|| {
                alloc(
                    self.device,
                    DType::F32,
                    vec![self.rows, HEADS, WINDOW + 512],
                    "V4.1 matrix scores",
                )
            })
            .transpose()?;
        let bank = self
            .served
            .and_then(|served| served.graft.as_ref())
            .and_then(|bank| bank.for_layer(layer));
        let slab = buffers.attention_kv;
        self.session.barrier_between(
            &[&q, slab, &window, sinks, top_k.unwrap_or(slab)],
            &[output, self.invalid],
        );
        let p = DeepSeek41AttentionParams {
            start_pos: self.start as u32,
            window_offset: buffers.window_offset as u32,
            compressed_offset: buffers.compressed_offset.unwrap_or(0) as u32,
            ratio,
        };
        if self.served.is_none() {
            dispatch_deepseek41_attention(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &q,
                slab,
                &window,
                sinks,
                top_k,
                scores.as_ref(),
                self.invalid,
                output,
                &p,
            )?;
        } else if self.rows <= 16 && self.floor.is_none() {
            let scratch = alloc(
                self.device,
                DType::F32,
                vec![self.rows, HEADS, 8, DIM + 2],
                "decode attention partials",
            )?;
            // Fused projection and tensor attention end at six rows. Up
            // to sixteen rows still use the decode softmax, not prefill.
            let policy = if self.rows <= 6 {
                DeepSeek41DecodePolicy::Fused
            } else {
                DeepSeek41DecodePolicy::Unfused
            };
            // Fused selection pads to TOP_K with -1. Padding changes the
            // split boundaries (and rounding) even though those picks are masked.
            let k = match (top_k, policy) {
                (None, _) => 0,
                (Some(_), DeepSeek41DecodePolicy::Fused) => TOP_K as u32,
                (Some(_), DeepSeek41DecodePolicy::Unfused) => {
                    ((self.start + self.rows) / ratio as usize).min(TOP_K) as u32
                }
            };
            tracing::trace!(
                layer,
                start = self.start,
                rows = self.rows,
                k,
                ?policy,
                "Flash-1017 decode"
            );
            dispatch_deepseek41_decode_with_bank(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &q,
                slab,
                &window,
                sinks,
                top_k,
                phases,
                &scratch,
                self.invalid,
                output,
                &p,
                k,
                policy,
                bank,
            )?;
        } else {
            // A full span can share a launch only when its logical K cannot
            // change. Rows after the first window read only incoming values.
            // Publish the ring before any tail, which keeps its original grid.
            let merge = self.rows >= 2 * SPAN
                && ratio != 0
                && self.floor.is_none()
                && matches!(self.shape, DeepSeek41Shape::Main)
                && self.device.name() == "Apple M5 Ultra";
            let mut offset = 0;
            while offset < self.rows {
                let left = self.rows - offset;
                let n = if merge
                    && left >= 2 * SPAN
                    && (self.start + offset + SPAN) / ratio as usize >= TOP_K
                {
                    left / SPAN * SPAN
                } else {
                    left.min(SPAN)
                };
                let start = self.start + offset;
                let p = DeepSeek41AttentionParams {
                    start_pos: start as u32,
                    ..p
                };
                let k = (start + n)
                    .checked_div(ratio as usize)
                    .unwrap_or(0)
                    .min(TOP_K) as u32;
                let route = match (k % 64 == 0, self.rows > SPAN) {
                    (true, true) => DeepSeek41PrefillRoute::FlashGrouped,
                    (true, false) => DeepSeek41PrefillRoute::Gather,
                    (false, _) => DeepSeek41PrefillRoute::Wide,
                };
                let slice = |b: &MlxBuffer, axis: usize| -> Result<MlxBuffer> {
                    let width = b.element_count() / self.rows;
                    let mut shape = b.shape().to_vec();
                    shape[axis] = n;
                    Ok(
                        b.slice_view((offset * width * b.dtype().size_of()) as u64, n * width)
                            .with_shape(shape)?,
                    )
                };
                tracing::trace!(
                    layer,
                    start,
                    rows = n,
                    k,
                    floor = self.floor,
                    ?route,
                    "Flash-1017 served attention"
                );
                let incoming = slice(&window, 1)?;
                let out = slice(output, 1)?;
                let picks = top_k.map(|x| slice(x, 1)).transpose()?;
                self.session.barrier_between(&[slab], &[&out, self.invalid]);
                dispatch_deepseek41_prefill_with_bank(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &slice(&q, 1)?,
                    slab,
                    &incoming,
                    sinks,
                    picks.as_ref(),
                    &slice(phases, 0)?,
                    self.invalid,
                    &out,
                    &p,
                    self.floor.unwrap_or(0) as u32,
                    k,
                    route,
                    bank,
                )?;
                self.commit_window(&incoming, &out, slab, &p, n)?;
                offset += n;
            }
        }
        #[cfg(test)]
        {
            for (name, view) in [("q", &q), ("output", output), ("sinks", sinks)] {
                trace::hold(&format!("blk.{layer}.{name}"), view)?;
            }
            if let Some(ids) = top_k {
                trace::snapshot(self, &format!("blk.{layer}.top_k"), ids)?;
            }
        }
        if self.served.is_none() || (self.rows <= 16 && self.floor.is_none()) {
            self.commit_window(&window, output, slab, &p, self.rows)?;
        }
        #[cfg(test)]
        {
            let ring = slab.slice_view((buffers.window_offset * DIM * 2) as u64, WINDOW * DIM);
            let end = self.start + self.rows;
            trace::snapshot(
                self,
                &format!("blk.{layer}.ring"),
                &ring.slice_view(0, end.min(WINDOW) * DIM),
            )?;
            if let Some(offset) = buffers.compressed_offset {
                let rows = end / ratio as usize;
                if rows > 0 {
                    trace::snapshot(
                        self,
                        &format!("blk.{layer}.compressed"),
                        &slab.slice_view((offset * DIM * 2) as u64, rows * DIM),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn commit_window(
        &mut self,
        window: &MlxBuffer,
        output: &MlxBuffer,
        slab: &MlxBuffer,
        p: &DeepSeek41AttentionParams,
        rows: usize,
    ) -> Result<()> {
        let keep = rows.min(WINDOW);
        let skip = rows - keep;
        let ring = slab.slice_view((p.window_offset as usize * DIM * 2) as u64, WINDOW * DIM);
        let tail = window.slice_view((skip * DIM * 2) as u64, keep * DIM);
        self.session.barrier_between(&[output, &tail], &[slab]);
        dispatch_kv_cache_copy(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &tail,
            &ring,
            ((p.start_pos as usize + skip) % WINDOW) as u32,
            DIM as u32,
            keep as u32,
            WINDOW as u32,
            true,
        )?;
        Ok(())
    }

    pub(super) fn query_window(
        &mut self,
        layer: usize,
        input: &mut linear::ProjectionInput<'_>,
        phases: &MlxBuffer,
    ) -> Result<(MlxBuffer, MlxBuffer, MlxBuffer)> {
        let (qr, q) = self.project_query(layer, input)?;
        let q = self.rotate_query(&q, phases)?;
        let window = self.window(layer, input, phases)?;
        Ok((qr, q, window))
    }

    pub(super) fn project_query(
        &mut self,
        layer: usize,
        input: &mut linear::ProjectionInput<'_>,
    ) -> Result<(MlxBuffer, MlxBuffer)> {
        let a = self.linear_with_input(
            input,
            &format!("blk.{layer}.attn_q_a.weight"),
            true,
            true,
            alloc,
            &mut None,
        )?;
        let qr = self.norm(&a, &format!("blk.{layer}.attn_q_a_norm.weight"))?;
        // Only q_a is normalized. There is no per-head normalization after q_b.
        let name = format!("blk.{layer}.attn_q_b.weight");
        // A trace retains the unrotated projection, so it never takes this path.
        if self.compact_attention() {
            let (weight, source) = self.weights.projection_ref(&name)?;
            if source == mlx_native::GgmlType::F32
                && weight.buffer.dtype() == DType::BF16
                && weight.shape == [HEADS * DIM, 1280]
            {
                let input = self.bf16(&qr)?;
                let q = alloc(self.device, DType::BF16, vec![self.rows, HEADS * DIM], &name)?;
                self.session.barrier_between(&[&input, weight.buffer], &[&q]);
                dispatch_deepseek41_served_dense_bf16(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &input,
                    weight.buffer,
                    &q,
                )?;
                return Ok((qr, q));
            }
        }
        let q = self.linear(&qr, &name, true, true)?;
        Ok((qr, q))
    }

    pub(super) fn rotate_query(&mut self, q: &MlxBuffer, phases: &MlxBuffer) -> Result<MlxBuffer> {
        if q.dtype() == DType::BF16 {
            // Q-B has already rounded all channels. Only the rotary tail changes.
            let heads = q.with_shape(vec![1, self.rows, HEADS, DIM])?;
            self.session.barrier_between(&[&heads, phases], &[&heads]);
            dispatch_deepseek41_rotate_tail_in_place(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &heads,
                phases,
            )?;
            return Ok(heads);
        }
        self.rotate(&q.with_shape(vec![self.rows, HEADS, DIM])?, phases, false)
    }

    pub(super) fn window(
        &mut self,
        layer: usize,
        input: &mut linear::ProjectionInput<'_>,
        phases: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let kv = self.project_window(layer, input)?;
        self.rotate_window(layer, &kv, phases)
    }

    pub(super) fn project_window(
        &mut self,
        layer: usize,
        input: &mut linear::ProjectionInput<'_>,
    ) -> Result<MlxBuffer> {
        let kv = self.linear_with_input(
            input,
            &format!("blk.{layer}.attn_kv.weight"),
            true,
            true,
            alloc,
            &mut None,
        )?;
        self.norm(&kv, &format!("blk.{layer}.attn_kv_a_norm.weight"))
    }

    pub(super) fn rotate_window(
        &mut self,
        layer: usize,
        kv: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        #[cfg(not(test))]
        let _ = layer;
        let rotated = self.rotate(&kv.with_shape(vec![self.rows, 1, DIM])?, phases, false)?;
        #[cfg(test)]
        let raw = trace::capturing()
            .then(|| self.f32(&rotated.with_shape(vec![self.rows, 1, DIM])?))
            .transpose()?;
        self.quant_bf16_in_place(&rotated.with_shape(vec![self.rows, DIM])?, FP8)?;
        let window = rotated.with_shape(vec![1, self.rows, DIM])?;
        #[cfg(test)]
        if let Some(raw) = raw {
            trace::quant(&format!("blk.{layer}.window"), &raw, &window)?;
        }
        Ok(window)
    }

    pub(super) fn attention_output(
        &mut self,
        layer: usize,
        output: &MlxBuffer,
        phases: &MlxBuffer,
        expansion: &mut Option<hc::Expansion<'_>>,
    ) -> Result<MlxBuffer> {
        let values = if self.served.is_some() {
            output.with_shape(vec![self.rows, HEADS * DIM])?
        } else {
            let values = self.f32(&output.with_shape(vec![self.rows, HEADS, DIM])?)?;
            let rotated = self.rotate(&values, phases, true)?;
            let rotated = self.f32(&rotated.with_shape(values.shape().to_vec())?)?;
            let values =
                self.fake_quant(&rotated.with_shape(vec![self.rows, HEADS * DIM])?, FP8)?;
            #[cfg(test)]
            trace::quant(&format!("blk.{layer}.values"), &rotated, &values)?;
            values
        };
        self.project_heads(layer, &values, expansion)
    }

    pub(super) fn project_heads(
        &mut self,
        layer: usize,
        values: &MlxBuffer,
        expansion: &mut Option<hc::Expansion<'_>>,
    ) -> Result<MlxBuffer> {
        let name = format!("blk.{layer}.attn_output_b.weight");
        // Grouped A already rounds each result to BF16. Keep it in
        // that representation only when B would pack it straight back.
        let widened;
        let values = if values.dtype() == DType::BF16 && self.served.is_some() {
            let (b, source) = self.weights.projection_ref(&name)?;
            let a = self
                .weights
                .raw_matrix(&format!("blk.{layer}.attn_output_a.weight"))?;
            if source == mlx_native::GgmlType::F32
                && a.dtype() == DType::BF16
                && b.buffer.dtype() == DType::BF16
                && b.shape == [5120, 8192]
            {
                let mid = alloc(self.device, DType::BF16, vec![self.rows, 8192], "grouped A")?;
                let out = alloc(self.device, DType::F32, vec![self.rows, 5120], &name)?;
                self.session.barrier_between(&[values, a], &[&mid]);
                dispatch_deepseek41_served_dense_bf16(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    values,
                    a,
                    &mid,
                )?;
                self.project_spans(&mid, b.buffer, &out, 0, false)?;
                return Ok(out);
            }
            // Noncompact weights still require the original F32 group input.
            widened = self.f32(values)?;
            &widened
        } else {
            values
        };
        // Packed O-A rounds to BF16 before widening. Keep only those bits
        // when O-B can read them directly, without touching singleton HC.
        let verify = matches!(self.rows, 2 | 4..=6)
            && self.served.is_some()
            && self.floor.is_none()
            && expansion.is_none()
            && matches!(self.shape, DeepSeek41Shape::Main)
            && (self.cfg.output_groups, self.cfg.o_lora_rank) == (8, 1024)
            && self.device.name() == "Apple M5 Ultra";
        #[cfg(test)]
        let verify = verify && !trace::capturing();
        if let (true, GraphWeights::Target(target)) = (verify, &self.weights) {
            let a_name = format!("blk.{layer}.attn_output_a.weight");
            if let (Some(a), Some(b)) =
                (target.decode_weights(&a_name), target.decode_weights(&name))
            {
                let mid = alloc(self.device, DType::BF16, vec![self.rows, 8192], "grouped A")?;
                let out = alloc(self.device, DType::F32, vec![self.rows, 5120], &name)?;
                self.session.barrier_between(&[values], &[&mid]);
                a.dispatch(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    values,
                    &mid,
                )?;
                self.session.barrier_between(&[&mid], &[&out]);
                b.dispatch(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &mid,
                    &out,
                )?;
                return Ok(out);
            }
        }
        let projected = self.output_groups(layer, values)?;
        self.linear_with_input(
            &mut linear::ProjectionInput::new(&projected),
            &name,
            true,
            true,
            alloc,
            expansion,
        )
    }

    fn output_groups(&mut self, layer: usize, input: &MlxBuffer) -> Result<MlxBuffer> {
        let groups = self.cfg.output_groups as usize;
        let rank = self.cfg.o_lora_rank as usize;
        let width = HEADS * DIM / groups;
        let rows = self.rows;
        let name = format!("blk.{layer}.attn_output_a.weight");
        let weights = self.weights.raw_matrix(&name)?;
        let short = self.served.is_some() && self.floor.is_none() && rows <= 6;
        if let (true, GraphWeights::Target(target)) = (short, &self.weights) {
            let out = alloc(
                self.device,
                DType::F32,
                vec![rows, groups * rank],
                "served head projection",
            )?;
            if let Some(decode) = target.decode_weights(&name) {
                self.session.barrier_between(&[input], &[&out]);
                decode.dispatch(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    input,
                    &out,
                )?;
            } else {
                self.session.barrier_between(&[input, weights], &[&out]);
                mlx_native::ops::deepseek41_served_projection::dispatch_deepseek41_served_projection(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    input,
                    weights,
                    &out,
                )?;
            }
            return Ok(out);
        }
        // Grouped output A runs per attention span, before joining for B.
        // Below the 1024-row dense materialization boundary, a short final
        // span uses the vector reduction even after full matrix spans.
        let grouped = (groups, rank) == (8, 1024);
        if self.served.is_some() && (grouped || (rows >= 8 && rank % 32 == 0)) {
            let out = alloc(
                self.device,
                DType::F32,
                vec![rows, groups * rank],
                "served grouped projection",
            )?;
            let tail = rows % SPAN;
            let vector = grouped && vector_output_tail(rows);
            if let (true, GraphWeights::Draft(draft)) = (vector && rows == 5, self.weights) {
                if let Some(codes) = draft.packed_projection(&name) {
                    self.session.barrier_between(&[input], &[&out]);
                    codes.dispatch(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        input,
                        &out,
                    )?;
                    return Ok(out);
                }
            }
            self.project_spans(input, weights, &out, if vector { tail } else { 0 }, vector)?;
            return Ok(out);
        }
        let separated = if rows == 1 {
            input.with_shape(vec![groups, rows, width])?
        } else {
            let out = alloc(
                self.device,
                DType::F32,
                vec![groups, rows, width],
                "V4.1 grouped heads",
            )?;
            self.session.barrier_between(&[input], &[&out]);
            permute_021_f32(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                input,
                &out,
                rows,
                groups,
                width,
            )?;
            out
        };
        let projected = alloc(
            self.device,
            DType::F32,
            vec![groups, rows, rank],
            "V4.1 grouped projection",
        )?;
        for group in 0..groups {
            let slice = |buf: &MlxBuffer, m, n| {
                let count = m * n;
                buf.slice_view((group * count * buf.dtype().size_of()) as u64, count)
                    .with_shape(vec![m, n])
            };
            let x = slice(&separated, rows, width)?;
            let w = slice(weights, rank, width)?;
            let out = slice(&projected, rows, rank)?;
            if self.served.is_some() {
                self.dense_bf16_into(&x, &w, &out)?;
            } else {
                // Full-forward WO-A follows the grouped BF16 einsum. A
                // different reduction can change the next FP8 input code.
                self.session.barrier_between(&[&x, &w], &[&out]);
                dispatch_deepseek41_grouped_bf16(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &x,
                    &w,
                    &out,
                )?;
            }
        }
        if rows == 1 {
            return self.rounded(&projected.with_shape(vec![rows, groups * rank])?);
        }
        let output = alloc(
            self.device,
            DType::F32,
            vec![rows, groups * rank],
            "V4.1 joined projection",
        )?;
        self.session.barrier_between(&[&projected], &[&output]);
        permute_021_f32(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &projected,
            &output,
            groups,
            rows,
            rank,
        )?;
        self.rounded(&output)
    }
}
