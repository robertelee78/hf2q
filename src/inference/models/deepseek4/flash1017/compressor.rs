//! Source-only compressed KV and index keys. Both derive from the same
//! normalized latent, but only the key projection sees it before RoPE.

use super::*;
use crate::inference::models::deepseek4::cache::flash1017::{
    arena::Forward, storage::LayerBuffers,
};
use crate::inference::models::deepseek4::layer_plan::Compressor1017;
use mlx_native::ops::deepseek41_compressor::{
    dispatch_deepseek41_compressor, DeepSeek41CompressorParams, DEEPSEEK41_COMPRESS_RATIO,
};
use mlx_native::ops::deepseek41_indexer::DEEPSEEK41_INDEXER_HEAD_DIM as KEY_DIM;
use mlx_native::ops::deepseek41_served_dense::dispatch_deepseek41_served_span_mm;
use mlx_native::ops::deepseek_sparse_attention::DEEPSEEK_SPARSE_HEAD_DIM as KV_DIM;
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy;

impl Encode<'_, '_> {
    pub(super) fn publish_compressed_rows(
        &mut self,
        layer: usize,
        compressor: Compressor1017,
        x: &MlxBuffer,
        arena: &mut Forward<'_>,
        buffers: &LayerBuffers<'_>,
    ) -> Result<()> {
        // A partial commit rereads only the source's unrounded pair, after
        // all layers have run. Never lend those two outputs back to scratch.
        let retain = arena.verified.is_some() && compressor == Compressor1017::Gated;
        let allocate = if retain { alloc_persistent } else { alloc };
        let mut projected = None;
        arena.publish_rows(layer, |compressed, keys| {
            let norm = format!("blk.{layer}.attn_compressor_norm.weight");
            let kv = self.linear_alloc(
                x,
                &format!("blk.{layer}.attn_compressor_kv.weight"),
                false,
                compressor == Compressor1017::Projection,
                allocate,
            )?;
            let (latent, first, phases) = match compressor {
                Compressor1017::Gated => {
                    let gate = self.linear_alloc(
                        x,
                        &format!("blk.{layer}.attn_compressor_gate.weight"),
                        false,
                        false,
                        allocate,
                    )?;
                    #[cfg(test)]
                    {
                        trace::hold(&format!("blk.{layer}.pair_kv"), &kv)?;
                        trace::hold(&format!("blk.{layer}.pair_gate"), &gate)?;
                    }
                    self.pool_pairs(&kv, &gate, &norm, compressed, buffers)?;
                    if let Some(cut) = buffers.cut {
                        let saved = cut.pools(layer).context("missing encoder cut pair")?;
                        // The latest cut is E-1: save [E-5, E-1), not the last row.
                        for (src, dst) in [&kv, &gate].into_iter().zip(saved) {
                            self.session.barrier_between(&[src], &[dst]);
                            mlx_native::ops::copy::dispatch_copy_f32(
                                self.session.encoder_mut(),
                                self.registry,
                                self.device.metal_device(),
                                src,
                                dst,
                                (self.rows - 1 - dst.shape()[0]) * KV_DIM,
                                0,
                                dst.element_count(),
                            )?;
                        }
                    }
                    if retain {
                        projected = Some([kv, gate]);
                    }
                    // State advances even when the only input is the first
                    // half of a pair. The native dummy row is not a latent.
                    if keys.is_none() {
                        return Ok(());
                    }
                    let first = self.start / DEEPSEEK41_COMPRESS_RATIO;
                    let phases = self
                        .rotary
                        .pairs
                        .as_ref()
                        .context("missing V4.1 pair phases")?;
                    let pooled = compressed.with_shape(vec![phases.shape()[0], KV_DIM])?;
                    (self.f32(&pooled)?, first, phases)
                }
                Compressor1017::Projection => {
                    (self.norm(&kv, &norm)?, self.start, &self.rotary.compressed)
                }
            };
            #[cfg(test)]
            trace::hold(&format!("blk.{layer}.latent"), &latent)?;

            let keys = keys.context("V4.1 compressed rows need index keys")?;
            let k = self.index_keys(layer, &latent, compressor)?;
            let k = self.norm(&k, &format!("blk.{layer}.indexer.k_norm.weight"))?;
            self.rotate_compressed(
                &k,
                phases,
                keys,
                DeepSeek41ActivationFormat::Mxfp4E2m1E8m0Block32,
                #[cfg(test)]
                &format!("blk.{layer}.key_raw"),
            )?;
            #[cfg(test)]
            trace::snapshot(self, &format!("blk.{layer}.key"), keys)?;
            self.append_compressed(
                keys,
                buffers.index.context("missing V4.1 key cache")?,
                first,
            )?;

            self.rotate_compressed(
                &latent,
                phases,
                compressed,
                DeepSeek41ActivationFormat::KvFp4E2m1E4m3Block16,
                #[cfg(test)]
                &format!("blk.{layer}.latent_rotary_raw"),
            )?;
            #[cfg(test)]
            trace::snapshot(self, &format!("blk.{layer}.latent_rotary"), compressed)?;
            let offset = buffers
                .compressed_offset
                .context("missing V4.1 KV offset")?;
            self.append_compressed(compressed, buffers.attention_kv, offset + first)
        })?;
        if let (Some(rows), Some(pair)) = (&mut arena.verified, projected) {
            rows.push((layer, pair));
        }
        Ok(())
    }

    // Reuse the arena only after the key projection has read the latent.
    // Its producer and the cache copy both use native-width BF16 rows.
    fn rotate_compressed(
        &mut self,
        input: &MlxBuffer,
        phases: &MlxBuffer,
        output: &MlxBuffer,
        format: DeepSeek41ActivationFormat,
        #[cfg(test)] label: &str,
    ) -> Result<()> {
        let rows = phases.shape()[0];
        let width = input.shape()[1];
        let shape = vec![1, rows, 1, width];
        self.rotate_into(
            &input.with_shape(shape.clone())?,
            phases,
            &output.with_shape(shape)?,
            false,
        )?;
        #[cfg(test)]
        if trace::capturing() {
            let raw = self.f32(&output.with_shape(vec![rows, 1, width])?)?;
            trace::hold(label, &raw)?;
        }
        self.quant_bf16_in_place(&output.with_shape(vec![rows, width])?, format)
    }

    // The index key matrix sees one span of at most 256 tokens, not
    // the whole prefill. Pooling halves that width before choosing split K.
    fn index_keys(
        &mut self,
        layer: usize,
        latent: &MlxBuffer,
        compressor: Compressor1017,
    ) -> Result<MlxBuffer> {
        let name = format!("blk.{layer}.indexer.attn_k.weight");
        let rows = latent.shape()[0];
        if self.served.is_none() || rows < 16 {
            return self.linear(latent, &name, false, true);
        }
        let weight = self.weights.raw_matrix_ref(&name)?;
        let keys = alloc(self.device, DType::F32, vec![rows, KEY_DIM], &name)?;
        let span = match compressor {
            Compressor1017::Gated => 256 / DEEPSEEK41_COMPRESS_RATIO,
            Compressor1017::Projection => 256,
        };
        self.session
            .barrier_between(&[latent, weight.buffer], &[&keys]);
        for start in (0..rows).step_by(span) {
            let count = span.min(rows - start);
            let part = |tensor: &MlxBuffer, width: usize| {
                tensor
                    .slice_view((start * width * size_of::<f32>()) as u64, count * width)
                    .with_shape(vec![count, width])
            };
            let x = part(latent, KV_DIM)?;
            let out = part(&keys, KEY_DIM)?;
            if count < 16 {
                self.dense_bf16_into(&x, weight.buffer, &out)?;
                self.round_owned(out)?;
            } else {
                dispatch_deepseek41_served_span_mm(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &x,
                    weight.buffer,
                    &out,
                )?;
            }
        }
        Ok(keys)
    }

    fn pool_pairs(
        &mut self,
        kv: &MlxBuffer,
        gate: &MlxBuffer,
        norm: &str,
        output: &MlxBuffer,
        buffers: &LayerBuffers<'_>,
    ) -> Result<()> {
        let [kv_state, gate_state] = buffers.pending.context("missing V4.1 compressor state")?;
        let state_shape = || vec![1, DEEPSEEK41_COMPRESS_RATIO, KV_DIM];
        let kv_state = kv_state.with_shape(state_shape())?;
        let gate_state = gate_state.with_shape(state_shape())?;
        // Pool allocations may be larger than the logical projection; the
        // native compressor requires an exact byte extent on every binding.
        let projected = |x: &MlxBuffer| {
            x.slice_view(0, self.rows * KV_DIM)
                .with_shape(vec![1, self.rows, KV_DIM])
        };
        let kv = projected(kv)?;
        let gate = projected(gate)?;
        let norm = self.weights.f32_state(norm)?;
        self.session.barrier_between(
            &[&kv, &gate, norm, &kv_state, &gate_state],
            &[&kv_state, &gate_state, output],
        );
        let pool = if self.served.is_some() {
            mlx_native::ops::deepseek41_compressor::dispatch_deepseek41_served_pool
        } else {
            dispatch_deepseek41_compressor
        };
        pool(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            &kv,
            &gate,
            norm,
            &kv_state,
            &gate_state,
            output,
            buffers.attention_kv,
            &DeepSeek41CompressorParams {
                batch: 1,
                seq_len: self.rows as u32,
                start_pos: self.start as u32,
                ratio: DEEPSEEK41_COMPRESS_RATIO as u32,
                head_dim: KV_DIM as u32,
                // Cache writes must wait for rotation and FP4 reconstruction.
                cache_len: 0,
                epsilon: self.cfg.rms_norm_eps,
                write_cache: 0,
            },
        )?;
        Ok(())
    }

    fn append_compressed(
        &mut self,
        rows: &MlxBuffer,
        cache: &MlxBuffer,
        first: usize,
    ) -> Result<()> {
        let width = rows.shape()[2];
        self.session.barrier_between(&[rows], &[cache]);
        dispatch_kv_cache_copy(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            rows,
            cache,
            first as u32,
            width as u32,
            rows.shape()[1] as u32,
            (cache.element_count() / width) as u32,
            false,
        )?;
        Ok(())
    }
}
