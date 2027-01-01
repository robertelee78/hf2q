//! One proposal graph for several agents. All their rows go through each
//! weight matrix together; attention and the Markov head stay per agent. The
//! sums of a wider product round differently, so a guess can differ from the
//! one the agent would get alone. The target checks every guess either way.
use super::super::joint::span;
use super::super::attention::HEADS;
use super::*;

pub(super) struct Seat<'a> {
    pub(super) start: usize,
    pub(super) first: u32,
    pub(super) rings: &'a [MlxBuffer; STAGES],
    pub(super) phases: &'a MlxBuffer,
    pub(super) dice: Option<crate::core::token_noise::Dice>,
}

impl Encode<'_, '_> {
    pub(super) fn draft_together(
        &mut self,
        weights: &DsparkWeights,
        seats: &[Seat<'_>],
        output: HeadOutput,
        started: &mut Vec<mlx_native::CommandEncoder>,
    ) -> Result<Vec<DraftBlock>> {
        let cfg = weights.config();
        let block = cfg.block_size;
        let rows = block * seats.len();
        let mut tokens = vec![cfg.noise_token_id; rows];
        for (tokens, seat) in tokens.chunks_exact_mut(block).zip(seats) {
            tokens[0] = seat.first;
        }
        self.rows = rows;
        let mut state = self.embed(&tokens)?;
        let mut previous =
            alloc_host_input(self.device, DType::F32, vec![rows, 4], "DSpark pre-mix")?;
        for row in previous.as_mut_slice::<f32>()?.chunks_exact_mut(4) {
            row.copy_from_slice(&[1., 0., 0., 0.]);
        }
        let next = alloc(self.device, DType::F32, vec![rows, 4], "DSpark next mix")?;
        for layer in 0..STAGES {
            let (x, post, comb) = self.hc_pre(layer, "attn", &state, &previous, &next)?;
            let y = self.draft_attention_together(layer, &x, seats, block)?;
            state = self.hc_post(&state, &y, &post, &comb)?;
            let (x, post, comb) = self.hc_pre(layer, "ffn", &state, &next, &previous)?;
            let y = self.ffn(layer, linear::ProjectionInput::new(&x), None, &mut None, None)?;
            state = self.hc_post(&state, &y, &post, &comb)?;
            // The GPU works on this layer while the next one is encoded.
            started.extend(self.submit_layer_prefix()?);
        }
        let (x, logits) = self.draft_logits(&state, &previous, output)?;
        self.rows = block;
        let mut blocks = Vec::new();
        for (i, seat) in seats.iter().enumerate() {
            let x = span(&x, i * block, block)?;
            let logits = span(&logits, i * block, block)?;
            self.session.begin_lane(0);
            blocks.push(self.draft_guesses(&x, logits, seat.first, weights, output, seat.dice)?);
            self.session.end_lane();
        }
        self.session.run_lanes();
        Ok(blocks)
    }

    fn draft_attention_together(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        seats: &[Seat<'_>],
        block: usize,
    ) -> Result<MlxBuffer> {
        let rows = self.rows;
        let mut input = linear::ProjectionInput::new(x);
        self.session.begin_lane(0);
        let (_, q) = self.project_query(layer, &mut input)?;
        let query = self.session.end_lane();
        self.session.begin_lane(0);
        let kv = self.project_window(layer, &mut input)?;
        let window = self.session.end_lane();
        let sinks = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_sinks.weight"))?;
        let shape = vec![rows, HEADS * DIM];
        let heads = alloc(self.device, DType::F32, shape, "DSpark attention")?;
        self.rows = block;
        for (i, seat) in seats.iter().enumerate() {
            let first = i * block;
            self.session.begin_lane(query);
            let q = self.rotate_query(&span(&q, first, block)?, seat.phases)?;
            let rotated = self.session.end_lane();
            self.session.begin_lane(window);
            let own = self.rotate_window(layer, &span(&kv, first, block)?, seat.phases)?;
            let rotated = rotated.max(self.session.end_lane());
            let out = span(&heads, first, block)?.with_shape(vec![1, block, HEADS, DIM])?;
            let ring = &seat.rings[layer];
            self.session.begin_lane(rotated);
            self.session
                .barrier_between(&[&q, ring, &own, sinks], &[&out, self.invalid]);
            dispatch_deepseek41_dspark_decode(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &q,
                ring,
                &own,
                sinks,
                seat.phases,
                self.invalid,
                &out,
                seat.start.try_into()?,
            )?;
            self.session.end_lane();
        }
        self.session.run_lanes();
        self.rows = rows;
        self.project_heads(layer, &heads, &mut None)
    }
}
