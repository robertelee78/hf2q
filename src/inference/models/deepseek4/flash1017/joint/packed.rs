//! The short served kernels keep the singleton reduction per row. Only
//! their row axis is shared: each append has its own absolute position,
//! causal window, compression state, candidate set and publication checks.
use super::*;
use attention::{DIM, HEADS};
use mlx_native::ops::deepseek_hyper_connection::DEEPSEEK_HC_MULT;

fn row(matrix: &MlxBuffer, index: usize) -> Result<MlxBuffer> {
    let width = matrix.shape()[1];
    let offset = index * width * matrix.dtype().size_of();
    Ok(matrix
        .slice_view(offset as u64, width)
        .with_shape(vec![1, width])?)
}

impl<'a> Encode<'a, '_> {
    pub(super) fn packed_decode(
        &mut self,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        prefetch: EngramPrefetch<'_>,
        width: usize,
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
        prefix: &mut Option<mlx_native::CommandEncoder>,
        bank: Option<&draft::PackedTaps>,
    ) -> Result<()> {
        // Encode layer zero while the reader gathers later layers. Join
        // before any Engram consumer or submission, including during verify.
        let lead = self.first_layer_independent();
        #[cfg(test)]
        let lead = lead && !DISABLE_PACKED_LEAD.get();
        let (mut selected, mut pending) = if lead {
            (&[][..], Some(prefetch))
        } else {
            (prefetch.wait()?, None)
        };
        // Physical slot order is also the Engram gather order. Undo the
        // permutation only when publishing the logits to the caller.
        let mut tokens = [0; MAX_SLOTS];
        for (id, lane) in tokens.iter_mut().zip(lanes.iter()) {
            *id = lane.tokens[0];
        }
        let n = lanes.len();
        self.rows = n;
        let input = self.embed(&tokens[..n])?;
        let mix = || {
            alloc(
                self.device,
                DType::F32,
                vec![n, DEEPSEEK_HC_MULT],
                "joint HC mix",
            )
        };
        let attn = mix()?;
        let mut ffn = mix()?;
        ForwardArena::reset_mix(&mut ffn, n)?;
        let mut scratch = MlxBufferPool::new();
        for layer in 0..self.cfg.layer_plans.len() {
            let _layer = LayerScratch::enter(&mut scratch);
            let injected =
                self.layer_engram(layer, &input, LayerRows::Ready(selected), width, None)?;
            let state = injected.as_ref().unwrap_or(&input);
            if let Some(bank) = bank {
                bank.record(self, layer, state)?;
            }
            let (x, post, comb) = self.hc_pre(layer, "attn", state, &ffn, &attn)?;
            let y = self
                .packed_attention(layer, &x, lanes, phases)
                .with_context(|| format!("V4.1 joint attention at layer {layer}"))?;
            let state = self.hc_post(state, &y, &post, &comb)?;
            let (x, post, comb) = self.hc_pre(layer, "ffn", &state, &attn, &ffn)?;
            let y = self
                .ffn(layer, &x, None, &mut None, None)
                .with_context(|| format!("V4.1 joint FFN at layer {layer}"))?;
            self.hc_post_into(&state, &y, &post, &comb, &input)?;
            self.session.barrier();
            if let Some(read) = pending.take() {
                selected = read.wait()?;
                #[cfg(test)]
                PACKED_LEADS.set(PACKED_LEADS.get() + 1);
            }
            if layer + 1 == DECODE_PREFIX_LAYERS {
                *prefix = self.submit_layer_prefix()?;
            }
        }
        let logits = self.forward_logits(&input, &ffn)?;
        for (i, lane) in lanes.iter().enumerate() {
            states[lane.order] = Some(row(&logits, i)?);
        }
        Ok(())
    }

    fn packed_attention(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
    ) -> Result<MlxBuffer> {
        let mut input = linear::ProjectionInput::new(x);
        let (qr, q) = self.project_query(layer, &mut input)?;
        let kv = self.project_window(layer, &mut input)?;
        let heads = alloc(
            self.device,
            DType::F32,
            vec![lanes.len(), HEADS * DIM],
            "joint heads",
        )?;
        for (i, lane) in lanes.iter_mut().enumerate() {
            self.select_lane(lane, phases);
            let phase = self.attention_phases(layer);
            let query = self.rotate_query(&row(&q, i)?, phase)?;
            let window = self.rotate_window(layer, &row(&kv, i)?, phase)?;
            let output = row(&heads, i)?.with_shape(vec![1, 1, HEADS, DIM])?;
            let buffers = lane.append.storage().layer(layer, lane.start + 1)?;
            lane.pass.packed_attention(layer, |pass| {
                self.attention_heads(
                    layer,
                    &row(x, i)?,
                    pass,
                    &buffers,
                    true,
                    attention::QueryWindow {
                        qr: row(&qr, i)?,
                        q: query,
                        window,
                        pending: None,
                    },
                    &output,
                )
            })?;
        }
        self.rows = lanes.len();
        self.project_heads(layer, &heads, &mut None)
    }
}
