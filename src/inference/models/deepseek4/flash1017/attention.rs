//! Full-forward attention uses the same chronological slots in every route.
//! Preserve the old ring until *all* queries have read their causal windows.

use super::super::cache::flash1017::{arena::Forward, storage::LayerBuffers};
use super::*;
use mlx_native::ops::deepseek41_attention::{
    dispatch_deepseek41_attention, dispatch_deepseek41_rotate, DeepSeek41AttentionParams,
};
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy;
use mlx_native::ops::transpose::permute_021_f32;

const HEADS: usize = 64;
const DIM: usize = 512;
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

impl Encode<'_, '_> {
    fn rotate(&mut self, x: &MlxBuffer, phases: &MlxBuffer, inverse: bool) -> Result<MlxBuffer> {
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
        self.session.barrier_between(&[&input, phases], &[&output]);
        dispatch_deepseek41_rotate(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            &input,
            phases,
            &output,
            inverse,
        )?;
        Ok(output)
    }

    pub(super) fn rope(
        &mut self,
        x: &MlxBuffer,
        phases: &MlxBuffer,
        inverse: bool,
    ) -> Result<MlxBuffer> {
        let output = self.rotate(x, phases, inverse)?;
        self.f32(&output.with_shape(x.shape().to_vec())?)
    }

    pub(super) fn attention(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        arena: &mut Forward<'_>,
        buffers: &LayerBuffers<'_>,
        flash: bool,
    ) -> Result<MlxBuffer> {
        let ratio = self.cfg.layer_plans[layer].ratio();
        let compressed = ratio != 0;
        let phases = if compressed {
            &self.rotary.compressed
        } else {
            &self.rotary.base
        };
        let (qr, q) = self.query(layer, x, phases)?;
        let window = self.window(layer, x, phases)?;
        self.shared_attention(layer, x, &qr, arena, buffers)?;
        let top_k = if compressed {
            arena.top_k(layer)?
        } else {
            None
        };
        let sinks = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_sinks.weight"))?;
        let scores = (!flash)
            .then(|| {
                alloc(
                    self.device,
                    DType::F32,
                    vec![self.rows, HEADS, WINDOW + 512],
                    "V4.1 matrix scores",
                )
            })
            .transpose()?;
        let output = alloc(
            self.device,
            DType::BF16,
            q.shape().to_vec(),
            "V4.1 attention output",
        )?;
        let slab = buffers.attention_kv;
        self.session.barrier_between(
            &[&q, slab, &window, sinks, top_k.unwrap_or(slab)],
            &[&output, self.invalid],
        );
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
            &output,
            &DeepSeek41AttentionParams {
                start_pos: self.start as u32,
                window_offset: buffers.window_offset as u32,
                compressed_offset: buffers.compressed_offset.unwrap_or(0) as u32,
                ratio,
            },
        )?;
        #[cfg(test)]
        {
            for (name, view) in [("q", &q), ("output", &output), ("sinks", sinks)] {
                trace::hold(&format!("blk.{layer}.{name}"), view)?;
            }
            if let Some(ids) = top_k {
                trace::snapshot(self, &format!("blk.{layer}.top_k"), ids)?;
            }
        }
        let keep = self.rows.min(WINDOW);
        let skip = self.rows - keep;
        let ring = slab.slice_view((buffers.window_offset * DIM * 2) as u64, WINDOW * DIM);
        let tail = window.slice_view((skip * DIM * 2) as u64, keep * DIM);
        self.session.barrier_between(&[&output, &tail], &[slab]);
        dispatch_kv_cache_copy(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &tail,
            &ring,
            ((self.start + skip) % WINDOW) as u32,
            DIM as u32,
            keep as u32,
            WINDOW as u32,
            true,
        )?;
        #[cfg(test)]
        {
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
        self.attention_output(layer, &output, phases)
    }

    pub(super) fn query(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<(MlxBuffer, MlxBuffer)> {
        let a = self.linear(x, &format!("blk.{layer}.attn_q_a.weight"), true, true)?;
        let qr = self.norm(&a, &format!("blk.{layer}.attn_q_a_norm.weight"))?;
        // Only q_a is normalized. There is no per-head normalization after q_b.
        let q = self.linear(&qr, &format!("blk.{layer}.attn_q_b.weight"), true, true)?;
        let q = self.rotate(&q.with_shape(vec![self.rows, HEADS, DIM])?, phases, false)?;
        Ok((qr, q))
    }

    pub(super) fn window(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let kv = self.linear(x, &format!("blk.{layer}.attn_kv.weight"), true, true)?;
        let kv = self.norm(&kv, &format!("blk.{layer}.attn_kv_a_norm.weight"))?;
        let kv = self.rope(&kv.with_shape(vec![self.rows, 1, DIM])?, phases, false)?;
        let window = self
            .quant_bf16(&kv.with_shape(vec![self.rows, DIM])?, FP8)?
            .with_shape(vec![1, self.rows, DIM])?;
        #[cfg(test)]
        trace::quant(&format!("blk.{layer}.window"), &kv, &window)?;
        Ok(window)
    }

    pub(super) fn attention_output(
        &mut self,
        layer: usize,
        output: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let values = self.f32(&output.with_shape(vec![self.rows, HEADS, DIM])?)?;
        let rotated = self.rope(&values, phases, true)?;
        let values = self.fake_quant(&rotated.with_shape(vec![self.rows, HEADS * DIM])?, FP8)?;
        #[cfg(test)]
        trace::quant(&format!("blk.{layer}.values"), &rotated, &values)?;
        let projected = self.output_groups(layer, &values)?;
        self.linear(
            &projected,
            &format!("blk.{layer}.attn_output_b.weight"),
            true,
            true,
        )
    }

    fn output_groups(&mut self, layer: usize, input: &MlxBuffer) -> Result<MlxBuffer> {
        let groups = self.cfg.output_groups as usize;
        let rank = self.cfg.o_lora_rank as usize;
        let width = HEADS * DIM / groups;
        let rows = self.rows;
        let weights = self
            .weights
            .raw_matrix(&format!("blk.{layer}.attn_output_a.weight"))?;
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
            self.dense_bf16_into(
                &slice(&separated, rows, width)?,
                &slice(weights, rank, width)?,
                &slice(&projected, rows, rank)?,
            )?;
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
