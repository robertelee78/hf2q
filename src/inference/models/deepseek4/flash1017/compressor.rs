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
        arena.publish_rows(layer, |compressed, keys| {
            let norm = format!("blk.{layer}.attn_compressor_norm.weight");
            let kv = self.linear(
                x,
                &format!("blk.{layer}.attn_compressor_kv.weight"),
                false,
                compressor == Compressor1017::Projection,
            )?;
            let (latent, first, phases) = match compressor {
                Compressor1017::Gated => {
                    let gate = self.linear(
                        x,
                        &format!("blk.{layer}.attn_compressor_gate.weight"),
                        false,
                        false,
                    )?;
                    #[cfg(test)]
                    {
                        trace::hold(&format!("blk.{layer}.pair_kv"), &kv)?;
                        trace::hold(&format!("blk.{layer}.pair_gate"), &gate)?;
                    }
                    self.pool_pairs(&kv, &gate, &norm, compressed, buffers)?;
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
            let count = phases.shape()[0];
            let k = self.linear(
                &latent,
                &format!("blk.{layer}.indexer.attn_k.weight"),
                false,
                true,
            )?;
            let k = self.norm(&k, &format!("blk.{layer}.indexer.k_norm.weight"))?;
            let k = self.rope(&k.with_shape(vec![count, 1, KEY_DIM])?, phases, false)?;
            self.quant_bf16_into(
                &k.with_shape(vec![count, KEY_DIM])?,
                DeepSeek41ActivationFormat::Mxfp4E2m1E8m0Block32,
                &keys.with_shape(vec![count, KEY_DIM])?,
            )?;
            #[cfg(test)]
            {
                trace::hold(&format!("blk.{layer}.key_raw"), &k)?;
                trace::snapshot(self, &format!("blk.{layer}.key"), keys)?;
            }
            self.append_compressed(
                keys,
                buffers.index.context("missing V4.1 key cache")?,
                first,
            )?;

            let kv = self.rope(&latent.with_shape(vec![count, 1, KV_DIM])?, phases, false)?;
            self.quant_bf16_into(
                &kv.with_shape(vec![count, KV_DIM])?,
                DeepSeek41ActivationFormat::KvFp4E2m1E4m3Block16,
                &compressed.with_shape(vec![count, KV_DIM])?,
            )?;
            #[cfg(test)]
            {
                trace::hold(&format!("blk.{layer}.latent_rotary_raw"), &kv)?;
                trace::snapshot(self, &format!("blk.{layer}.latent_rotary"), compressed)?;
            }
            let offset = buffers
                .compressed_offset
                .context("missing V4.1 KV offset")?;
            self.append_compressed(compressed, buffers.attention_kv, offset + first)
        })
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
        dispatch_deepseek41_compressor(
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
