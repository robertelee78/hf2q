//! Only the row axis of the short served kernels is shared. Each lane keeps
//! its own absolute positions, causal window, compressed state and candidates.
use super::*;
use attention::{DIM, HEADS};
use mlx_native::ops::deepseek_hyper_connection::DEEPSEEK_HC_MULT;

pub(super) struct Batch {
    input: MlxBuffer,
    attn: MlxBuffer,
    ffn: MlxBuffer,
}

pub(super) enum Capture<'a> {
    Singletons(Option<&'a draft::PackedTaps>),
    Verify(&'a [Option<draft::Seed>; MAX_SLOTS]),
}

pub(in super::super) fn span(matrix: &MlxBuffer, first: usize, rows: usize) -> Result<MlxBuffer> {
    let mut shape = matrix.shape().to_vec();
    let width = matrix.element_count() / shape[0];
    let offset = first * width * matrix.dtype().size_of();
    shape[0] = rows;
    Ok(matrix
        .slice_view(offset as u64, rows * width)
        .with_shape(shape)?)
}

impl<'a> Encode<'a, '_> {
    pub(super) fn packed_decode(
        &mut self,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        prefetch: EngramPrefetch<'_>,
        width: usize,
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
        first: &mut Vec<mlx_native::CommandEncoder>,
        prefix: &mut Option<mlx_native::CommandEncoder>,
        scratch: &mut MlxBufferPool,
        bank: Option<&draft::PackedTaps>,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        // Encode layer zero while the reader gathers later layers. Join
        // before any Engram consumer or submission, including during verify.
        let lead = self.first_layer_independent();
        let (mut selected, mut pending) = if lead {
            (&[][..], Some(prefetch))
        } else {
            (prefetch.wait()?, None)
        };
        // Physical slot order is also the Engram gather order. Undo the
        // permutation only when publishing the logits to the caller.
        let batch = self.pack_lanes(lanes)?;
        for layer in 0..self.cfg.layer_plans.len() {
            let _layer = LayerScratch::enter(scratch);
            self.packed_layer(
                layer,
                lanes,
                phases,
                &batch,
                LayerRows::Ready(selected),
                width,
                Capture::Singletons(bank),
                glp,
            )?;
            if let Some(read) = pending.take() {
                // The GPU computes layer zero while storage reads.
                if super::super::super::submission::retained_reference_pipeline_enabled() {
                    first.extend(self.submit_layer_prefix()?);
                }
                selected = read.wait()?;
            }
            if decode_cut(layer + 1) {
                first.extend(prefix.take());
                *prefix = self.submit_layer_prefix()?;
            }
        }
        self.publish_rows(lanes, &batch, states)
    }

    /// Back from the rows of one lane to those of all lanes in this graph.
    fn pack_rows(&mut self, rows: usize) {
        self.rows = rows;
        self.joint = rows > WRITING_ROWS;
    }

    pub(super) fn pack_lanes(&mut self, lanes: &[Lane<'_>]) -> Result<Batch> {
        let mut tokens = [0; JOINT_ROWS];
        let mut n = 0;
        for lane in lanes.iter() {
            let end = n + lane.tokens.len();
            tokens[n..end].copy_from_slice(lane.tokens);
            n = end;
        }
        self.pack_rows(n);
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

        Ok(Batch { input, attn, ffn })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn packed_layer(
        &mut self,
        layer: usize,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        batch: &Batch,
        selected: LayerRows<'_>,
        width: usize,
        capture: Capture<'_>,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        let Batch { input, attn, ffn } = batch;
        let n = input.shape()[0];
        self.pack_rows(n);
        // Steering is row-local: every hook covers all packed rows at once.
        let coefficients = self.standard_coefficients(layer, glp)?;
        let injected = self.layer_engram(layer, input, selected, width, None)?;
        let state = injected.as_ref().unwrap_or(input);
        match capture {
            Capture::Singletons(Some(bank)) => bank.record(self, layer, state)?,
            Capture::Verify(seeds) if layer + draft::STAGES >= self.cfg.layer_plans.len() => {
                // Keep the original per-slot FC fold, private invalid flag and
                // consumption range even when a neighbour rejects its suffix.
                let mut first = 0;
                for lane in lanes.iter() {
                    self.select_lane(lane, phases);
                    let part = span(state, first, self.rows)?;
                    let seed = seeds[lane.slot].as_ref().context("missing DSpark seed")?;
                    seed.taps().record(self, layer, &part)?;
                    first += self.rows;
                }
                self.pack_rows(n);
            }
            _ => {}
        }
        let (x, post, comb) = self.hc_pre(layer, "attn", state, ffn, attn)?;
        let y = self
            .packed_attention(layer, &x, lanes, phases)
            .with_context(|| format!("V4.1 joint attention at layer {layer}"))?;
        let joined = self.joins_steering(layer, glp, state);
        let state = if joined {
            let out = self.hc_output(state)?;
            self.hc_post_steered(layer, glp, state, &y, &post, &comb, &out, false)?;
            out
        } else {
            self.steer_standard(layer, glp, coefficients.as_ref(), &y, false)?;
            let state = self.hc_post(state, &y, &post, &comb)?;
            self.steer_lifted(layer, glp, coefficients.as_ref(), &state, &y, &post)?;
            state
        };
        let (x, post, comb) = self.hc_pre(layer, "ffn", &state, attn, ffn)?;
        let y = self
            .ffn(layer, linear::ProjectionInput::new(&x), None, &mut None, glp)
            .with_context(|| format!("V4.1 joint FFN at layer {layer}"))?;
        if joined {
            self.hc_post_steered(layer, glp, &state, &y, &post, &comb, input, true)?;
            self.session.barrier();
            return Ok(());
        }
        self.steer(layer, glp, GlpHookPoint::FfnOutPreResidual, &y)?;
        self.hc_post_into(&state, &y, &post, &comb, input)?;
        self.session.barrier();
        self.steer(layer, glp, GlpHookPoint::ResidualStreamPostLayer, input)?;
        self.steer_standard(layer, glp, coefficients.as_ref(), input, true)
    }
    pub(super) fn publish_rows(
        &mut self,
        lanes: &[Lane<'_>],
        batch: &Batch,
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
    ) -> Result<()> {
        self.pack_rows(batch.input.shape()[0]);
        let logits = self.forward_logits(&batch.input, &batch.ffn)?;
        let mut first = 0;
        for lane in lanes {
            let rows = lane.tokens.len();
            states[lane.order] = Some(span(&logits, first, rows)?);
            first += rows;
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
        let n = self.rows;
        let mut input = linear::ProjectionInput::new(x);
        // Both chains read the same input, which so few rows need not convert.
        self.session.begin_lane(0);
        let (qr, q) = self.project_query(layer, &mut input)?;
        let query = self.session.end_lane();
        self.session.begin_lane(0);
        let kv = self.project_window(layer, &mut input)?;
        let window = self.session.end_lane();
        let heads = alloc(self.device, DType::F32, vec![n, HEADS * DIM], "joint heads")?;
        let mut first = 0;
        // Each agent reads and writes its own cache, so they run side by side.
        for lane in lanes.iter_mut() {
            self.select_lane(lane, phases);
            let phase = self.attention_phases(layer);
            let rows = self.rows;
            let part = span(x, first, rows)?;
            self.session.begin_lane(query);
            let q = self.rotate_query(&span(&q, first, rows)?, phase)?;
            let rotated = self.session.end_lane();
            self.session.begin_lane(window);
            let own = self.rotate_window(layer, &span(&kv, first, rows)?, phase)?;
            let rotated = rotated.max(self.session.end_lane());
            let projected = attention::QueryWindow {
                qr: span(&qr, first, rows)?,
                q,
                window: own,
                pending: None,
            };
            let output = span(&heads, first, rows)?.with_shape(vec![1, rows, HEADS, DIM])?;
            let buffers = lane.append.storage().layer(layer, lane.start + rows)?;
            self.session.begin_lane(rotated);
            lane.pass.packed_attention(layer, |pass| {
                self.attention_heads(layer, &part, pass, &buffers, true, projected, &output)
            })?;
            self.session.end_lane();
            first += rows;
        }
        self.session.run_lanes();
        self.pack_rows(n);
        self.project_heads(layer, &heads, &mut None)
    }
}
