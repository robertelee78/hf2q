//! DSpark forward_head (model.py:1140–1159), temperature zero.

use super::super::forward_support::alloc_host_input;
use super::*;
use mlx_native::ops::argmax::dispatch_argmax_f32;
use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_projection;
use mlx_native::ops::deepseek41_served_markov::{
    dispatch_deepseek41_served_markov_select, MARKOV_PARTS,
};
use mlx_native::ops::elementwise::elementwise_add;
use mlx_native::ops::embedding_dense::{embedding_gather_dense_gpu_ids, EmbeddingDenseParams};
use mlx_native::ops::feature_concat::dispatch_feature_concat_f32;

/// Weight of the shared noise in a proposal. The drafter's scores are less
/// certain than the target's, so full noise overrules them too often.
const NOISE: f32 = 0.75;

/// Log odds that the target draws a guess, given that it drew every earlier
/// one: bias, and weights of the confidence head and of the guess's lead over
/// its runner-up (at most 6). Fitted for ADR-066 R1 at temperature one.
const ACCEPT: [f32; 3] = [-0.95, 0.72, 0.52];

impl DraftBlock {
    /// Keep the IDs, and turn the raw confidence into acceptance log odds with
    /// the lead of each winner over its runner-up. Call before the scratch
    /// that holds the scores is reused.
    pub(super) fn forecast(mut self) -> Result<(MlxBuffer, MlxBuffer)> {
        let odds = self.confidence.as_logical_mut_slice::<f32>()?;
        let rows = odds.len();
        let lead = |scores: &mut dyn Iterator<Item = f32>| {
            let (mut best, mut next) = (f32::MIN, f32::MIN);
            for x in scores {
                if x > best {
                    (best, next) = (x, best);
                } else if x > next {
                    next = x;
                }
            }
            best - next
        };
        for (i, odds) in odds.iter_mut().enumerate() {
            let margin = if let Some(parts) = &self.candidates {
                // One (ordered key, ID) winner per 128 tokens. A runner-up in
                // the winner's own part is missed, about once in a thousand.
                let parts = parts.as_logical_slice::<u32>()?;
                let part = &parts[i * 2 * MARKOV_PARTS..][..2 * MARKOV_PARTS];
                lead(&mut part.chunks_exact(2).map(|p| {
                    f32::from_bits(p[0] ^ if p[0] >> 31 == 1 { 1 << 31 } else { u32::MAX })
                }))
            } else {
                let scores = self.logits.as_logical_slice::<f32>()?;
                let vocab = scores.len() / rows;
                lead(&mut scores[i * vocab..][..vocab].iter().copied())
            };
            *odds = ACCEPT[0] + ACCEPT[1] * *odds + ACCEPT[2] * margin.min(6.);
        }
        Ok((self.ids, self.confidence))
    }
}

impl Encode<'_, '_> {
    pub(super) fn draft_heads(
        &mut self,
        state: &MlxBuffer,
        pre_mix: &MlxBuffer,
        first: u32,
        weights: &super::super::dspark::DsparkWeights,
        output: HeadOutput,
        dice: Option<crate::core::token_noise::Dice>,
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
        // Only predict() discards the logits. Diagnostics and teacher proposals
        // must retain every conditioned score, not just the greedy winner.
        let distributed = matches!(output, HeadOutput::ProposalScratch)
            && self.served.is_some()
            && matches!(self.shape, DeepSeek41Shape::Dspark)
            && self.device.name() == "Apple M5 Ultra";
        #[cfg(test)]
        let distributed = distributed && !trace::capturing() && TEACHER.get().is_none();
        let dice = dice.filter(|_| matches!(output, HeadOutput::ProposalScratch));
        let logits = self.vocabulary(&normalized, output)?;
        if let Some(dice) = dice {
            // The target maximizes logit/T + noise. Scaling the noise instead
            // gives the same winner and leaves the Markov head unscaled.
            let len = self.rows * vocab;
            let mut noise = alloc_host_input(self.device, DType::F32, vec![len], "draft noise")?;
            let rows = noise.as_mut_slice::<f32>()?.chunks_exact_mut(vocab);
            for (i, row) in rows.enumerate() {
                for (out, value) in row.iter_mut().zip(dice.row(i, vocab).iter()) {
                    *out = value * dice.temperature * NOISE;
                }
            }
            self.session.barrier_between(&[&logits, &noise], &[&logits]);
            elementwise_add(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &logits,
                &noise,
                &logits,
                len,
                DType::F32,
            )?;
        }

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

        // IDs and confidence always escape the scratch cycle.
        let mut ids = alloc_persistent(self.device, DType::U32, vec![self.rows + 1], "draft IDs")?;
        ids.as_mut_slice::<u32>()?[0] = first;
        enum Selection {
            Distributed(MlxBuffer),
            Materialized { count: MlxBuffer, peak: MlxBuffer },
        }
        let n = u32::try_from(vocab)?;
        let selection = if distributed {
            Selection::Distributed(alloc(
                self.device,
                DType::U32,
                vec![self.rows * MARKOV_PARTS, 2],
                "Markov candidates",
            )?)
        } else {
            let mut count = alloc_host_input(self.device, DType::U32, vec![1], "draft vocabulary")?;
            count.as_mut_slice::<u32>()?[0] = n;
            let peak = alloc(self.device, DType::F32, vec![1], "draft maximum")?;
            Selection::Materialized { count, peak }
        };
        let bias = self
            .served
            .is_none()
            .then(|| alloc(self.device, DType::F32, vec![1, vocab], "Markov logits"))
            .transpose()?;
        let gather = EmbeddingDenseParams {
            vocab_size: vocab,
            embed_dim: rank,
            n_tokens: 1,
        };
        let id = |i: usize| ids.slice_view((i * size_of::<u32>()) as u64, 1);
        #[cfg(test)]
        let teacher = if let Some(values) = TEACHER.get() {
            ensure!(values.len() == self.rows, "wrong teacher width");
            let mut buf = alloc_host_input(
                self.device,
                DType::U32,
                vec![self.rows],
                "teacher predecessors",
            )?;
            buf.as_mut_slice::<u32>()?.copy_from_slice(&values);
            Some(buf)
        } else {
            None
        };
        for i in 0..self.rows {
            let token = id(i);
            #[cfg(test)]
            let token = match &teacher {
                Some(values) => values.slice_view((i * size_of::<u32>()) as u64, 1),
                None => token,
            };
            let next = id(i + 1);
            let offset = (i * width + hidden) * size_of::<f32>();
            let embed = features
                .slice_view(offset as u64, rank)
                .with_shape(vec![1, rank])?;
            let row = logits.slice_view((i * vocab * size_of::<f32>()) as u64, vocab);
            let (count, peak) = match &selection {
                Selection::Distributed(parts) => {
                    // Keep every row's candidates for the acceptance forecast.
                    let len = 2 * MARKOV_PARTS;
                    let parts = &parts
                        .slice_view((i * len * size_of::<u32>()) as u64, len)
                        .with_shape(vec![MARKOV_PARTS, 2])?;
                    self.session
                        .barrier_between(&[table, head, &row, &token], &[&embed, parts, &next]);
                    dispatch_deepseek41_served_markov_select(
                        self.session.encoder_mut(),
                        self.registry,
                        self.device,
                        table,
                        head,
                        &row,
                        &token,
                        &embed,
                        parts,
                        &next,
                    )?;
                    continue;
                }
                Selection::Materialized { count, peak } => (count, peak),
            };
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
            if let Some(bias) = &bias {
                self.session.barrier_between(&[&embed, head], &[bias]);
                dispatch_deepseek41_projection(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &embed,
                    head,
                    bias,
                )?;
                self.session.barrier_between(&[&row, bias], &[&row]);
                elementwise_add(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device.metal_device(),
                    &row,
                    bias,
                    &row,
                    vocab,
                    DType::F32,
                )?;
            } else {
                self.session.barrier_between(&[&embed, head, &row], &[&row]);
                mlx_native::ops::deepseek41_served_markov::dispatch_deepseek41_served_markov(
                    self.session.encoder_mut(),
                    self.registry,
                    self.device,
                    &embed,
                    head,
                    &row,
                )?;
            }
            // Native argmax breaks ties by lower ID. Keep its nonfinite
            // sentinel (signed -1) in the block for validation after finish.
            self.session.barrier_between(&[&row, count], &[&next, peak]);
            dispatch_argmax_f32(
                self.session.encoder_mut(),
                self.registry,
                self.device.metal_device(),
                &row,
                &next,
                peak,
                count,
                n,
            )?;
        }

        let confidence =
            alloc_persistent(self.device, DType::F32, vec![self.rows, 1], "confidence")?;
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
            candidates: match selection {
                Selection::Distributed(parts) => Some(parts),
                Selection::Materialized { .. } => None,
            },
        })
    }
}

// At a fixed teacher state score all five conditionals under the same
// predecessors, even if the candidate would have chosen a different argmax.
#[cfg(test)]
thread_local! {
    static TEACHER: std::cell::Cell<Option<[u32;5]>>=const{std::cell::Cell::new(None)};
}
#[cfg(test)]
impl Draft {
    pub(crate) fn teacher_block(
        &self,
        model: &mut Flash1017,
        predecessors: [u32; 5],
    ) -> Result<DraftBlock> {
        ensure!(
            predecessors.iter().all(|&id| id < model.cfg.vocab_size),
            "invalid teacher predecessor"
        );
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEACHER.set(None);
            }
        }
        ensure!(TEACHER.get().is_none(), "nested teacher block");
        TEACHER.set(Some(predecessors));
        let _reset = Reset;
        self.propose(model, predecessors[0])
    }
}
