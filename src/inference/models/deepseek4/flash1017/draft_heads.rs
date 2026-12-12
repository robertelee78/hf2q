//! DSpark forward_head (model.py:1140–1159), temperature zero.

use super::super::forward_support::alloc_host_input;
use super::*;
use mlx_native::ops::argmax::dispatch_argmax_f32;
use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_projection;
use mlx_native::ops::elementwise::elementwise_add;
use mlx_native::ops::embedding_dense::{embedding_gather_dense_gpu_ids, EmbeddingDenseParams};
use mlx_native::ops::feature_concat::dispatch_feature_concat_f32;

impl Encode<'_, '_> {
    pub(super) fn draft_heads(
        &mut self,
        state: &MlxBuffer,
        pre_mix: &MlxBuffer,
        first: u32,
        weights: &super::super::dspark::DsparkWeights,
    ) -> Result<DraftBlock> {
        let cfg = weights.config();
        let vocab = cfg.vocab_size;
        let hidden = cfg.hidden_size;
        let rank = cfg.markov_rank;
        let width = hidden + rank;
        ensure!(
            (first as usize) < vocab && self.rows == cfg.block_size,
            "invalid DSpark head seed or block length"
        );
        let table = weights.tensor("markov_w1.weight")?.buffer;
        let head = weights.tensor("markov_w2.weight")?.buffer;
        let projection = weights.tensor("conf_proj.weight")?.buffer;
        let x = self.collapse(state, pre_mix)?;
        let normalized = self.norm(&x, "output_norm.weight")?;
        let logits = self.linear(&normalized, "output.weight", false, false)?;

        // Confidence uses the pre-norm hidden state. Gather each Markov row
        // directly into its suffix so the final dot spans both inputs once.
        let features = alloc(
            self.device,
            DType::F32,
            vec![self.rows, width],
            "DSpark confidence input",
        )?;
        self.session.barrier_between(&[&x], &[&features]);
        dispatch_feature_concat_f32(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &x,
            &features,
            self.rows.try_into()?,
            hidden.try_into()?,
            0,
            width.try_into()?,
        )?;

        let mut ids = alloc_host_input(self.device, DType::U32, vec![self.rows + 1], "draft IDs")?;
        ids.as_mut_slice::<u32>()?[0] = first;
        let mut count = alloc_host_input(self.device, DType::U32, vec![1], "draft vocabulary")?;
        let n = u32::try_from(vocab)?;
        count.as_mut_slice::<u32>()?[0] = n;
        let peak = alloc(self.device, DType::F32, vec![1], "draft maximum")?;
        let bias = alloc(self.device, DType::F32, vec![1, vocab], "Markov logits")?;
        let gather = EmbeddingDenseParams {
            vocab_size: vocab,
            embed_dim: rank,
            n_tokens: 1,
        };
        let id = |i: usize| ids.slice_view((i * size_of::<u32>()) as u64, 1);
        for i in 0..self.rows {
            let token = id(i);
            let next = id(i + 1);
            let offset = (i * width + hidden) * size_of::<f32>();
            let embed = features
                .slice_view(offset as u64, rank)
                .with_shape(vec![1, rank])?;
            self.session.barrier_between(&[table, &token], &[&embed]);
            embedding_gather_dense_gpu_ids(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                table,
                &token,
                &embed,
                &gather,
            )?;
            self.session.barrier_between(&[&embed, head], &[&bias]);
            dispatch_deepseek41_projection(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &embed,
                head,
                &bias,
            )?;
            let row = logits.slice_view((i * vocab * size_of::<f32>()) as u64, vocab);
            self.session.barrier_between(&[&row, &bias], &[&row]);
            elementwise_add(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &row,
                &bias,
                &row,
                vocab,
                DType::F32,
            )?;
            // Native argmax breaks ties by lower ID. Keep its nonfinite
            // sentinel (signed -1) in the block for validation after finish.
            self.session
                .barrier_between(&[&row, &count], &[&next, &peak]);
            dispatch_argmax_f32(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &row,
                &next,
                &peak,
                &count,
                n,
            )?;
        }

        let confidence = alloc(self.device, DType::F32, vec![self.rows, 1], "confidence")?;
        self.session
            .barrier_between(&[&features, projection], &[&confidence]);
        dispatch_deepseek41_projection(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            &features,
            projection,
            &confidence,
        )?;
        Ok(DraftBlock {
            ids: ids.view_dtype(DType::I32)?,
            logits,
            confidence: confidence.with_shape(vec![self.rows])?,
        })
    }
}
