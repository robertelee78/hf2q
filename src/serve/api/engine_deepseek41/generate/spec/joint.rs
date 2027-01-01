//! Request-local DSpark state for a cooperative worker.
use super::super::super::policy::{solo, Policy, RoundCost};
use super::*;
use std::time::Duration;
use crate::inference::models::deepseek4::cache::flash1017::prefix::cohort::Cohort;

#[derive(Default, Clone, Copy)]
pub(in crate::serve::api) struct Block {
    ids: [u32; 6],
    depth: usize,
    predicted: bool,
}

impl Block {
    pub(in crate::serve::api) fn inputs(&self) -> &[u32] {
        &self.ids[..=self.depth]
    }

    pub(in crate::serve::api) fn seed(&self) -> Option<u32> {
        self.predicted.then_some(self.ids[0])
    }
}

pub(in crate::serve::api) struct JointSpec {
    policy: Policy,
    rounds: Rounds,
    odds: [f32; 5],
    /// What drafting beside other agents was worth lately, in tokens a round.
    worth: f32,
    /// Poor rounds since drafting last was worth more than `HOPE`.
    poor: u8,
    /// Rounds left without the drafter, and how many the last pause had.
    rest: u8,
    pause: u8,
}

impl Default for JointSpec {
    fn default() -> Self {
        Self {
            policy: Policy::default(),
            rounds: Rounds::default(),
            odds: [0.; 5],
            worth: HOPE,
            poor: 0,
            rest: 0,
            pause: 0,
        }
    }
}

/// After a pause the text may have become easier to guess. Each fruitless
/// look makes the next pause longer.
const PAUSE: std::ops::RangeInclusive<u8> = 8..=32;

/// What a request is believed to gain before it was tried, in tokens a round.
const HOPE: f32 = 0.1;

/// One round says little: a pause needs this many that were worth less than
/// nothing since drafting last was worth more than hoped.
const POOR: u8 = 3;

impl JointSpec {
    /// Wall time of the shared steps this request decoded in. For the log
    /// only: it must never influence a length choice.
    pub(in crate::serve::api) fn add_time(&mut self, draft: Duration, verify: Duration) {
        self.rounds.draft += draft;
        self.rounds.verify += verify;
    }

    pub(in crate::serve::api) fn prepare(
        &mut self,
        cohort: &mut Cohort,
        draft: &Draft,
        slot: usize,
        token: u32,
        decode: &Decode,
        context: usize,
        lookup: bool,
        shared: bool,
    ) -> Result<Block> {
        let mut block = Block::default();
        block.ids[0] = token;
        let limit = cohort.lane_rows();
        let history = cohort.committed_tokens(slot)?;
        let remaining = decode.max_tokens - decode.generated.len();
        let available = context - history.len();
        let k = draft.block_size().min(5);
        let depth = proposal_depth(k, remaining, available, limit)?;
        if depth == 0 {
            return Ok(block);
        }
        if lookup && depth == 5 {
            if let Some(copy) = copy_proposals(history, token) {
                block.ids[1..].copy_from_slice(copy);
                block.depth = depth;
                return Ok(block);
            }
        }
        if shared && self.rest > 0 {
            self.rest -= 1;
            return Ok(block);
        }
        block.predicted = true;
        block.depth = depth;
        Ok(block)
    }

    /// The chance of each guess that this request may still use.
    pub(in crate::serve::api) fn odds(&self, block: &Block) -> Option<[f32; 5]> {
        let mut odds = self.odds;
        odds[block.depth..].fill(0.);
        block.predicted.then_some(odds)
    }

    /// This request's part of a round that several agents share.
    pub(in crate::serve::api) fn share(&mut self, block: &mut Block, (depth, worth): (usize, f32)) {
        block.depth = depth;
        self.worth = 0.85 * self.worth + 0.15 * worth;
        self.poor = self.poor.saturating_add((worth < 0.) as u8);
        if self.worth < 0. && self.poor >= POOR {
            self.pause = (2 * self.pause).clamp(*PAUSE.start(), *PAUSE.end());
            self.rest = self.pause;
            self.worth = HOPE;
            self.poor = 0;
        } else if self.worth > HOPE {
            self.pause = 0;
            self.poor = 0;
        }
    }

    pub(in crate::serve::api) fn apply_prediction(
        &mut self,
        block: &mut Block,
        draft: &Draft,
        ids: MlxBuffer,
        confidence: MlxBuffer,
        leads: &[f32],
        alone: Option<&RoundCost>,
        adaptive: bool,
    ) -> Result<()> {
        let k = draft.block_size().min(5);
        let ids = ids.as_logical_slice::<i32>()?;
        ensure!(
            block.predicted && ids.len() == k + 1 && ids[0] == block.ids[0] as i32,
            "DSpark proposal block changed"
        );
        if adaptive {
            let confidence = confidence.as_logical_slice::<f32>()?;
            ensure!(confidence.len() == k, "DSpark confidence block changed");
            let confidence = &confidence[..block.depth];
            self.odds = self.policy.odds(confidence);
            if let Some(cost) = alone {
                block.depth = solo(confidence, leads, cost);
            }
        }
        for (dst, &id) in block.ids[1..][..block.depth].iter_mut().zip(&ids[1..]) {
            *dst = id.try_into()?;
        }
        Ok(())
    }

    pub(in crate::serve::api) fn stage(
        &mut self,
        decode: &mut Decode,
        params: &SamplingParams,
        events: Option<&mpsc::Sender<GenerationEvent>>,
        tokenizer: &Tokenizer,
        eos: &[u32],
        vocab: usize,
        block: Block,
        mut logits: MlxBuffer,
        adaptive: bool,
    ) -> Result<(usize, Option<u32>)> {
        let inputs = block.inputs();
        ensure!(
            logits.shape() == [inputs.len(), vocab],
            "invalid joint DSpark target rows"
        );
        let mut rows = logits
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(vocab);
        let verified = verify_prefix(&inputs[1..], |_| {
            check_client(events)?;
            decode.draw(
                params,
                None,
                tokenizer,
                eos,
                rows.next().context("missing verification row")?,
            )
        })?;
        check_client(events)?;
        if block.predicted {
            self.rounds.record(block.depth, verified.accepted);
            if adaptive {
                self.policy
                    .observe(block.depth, verified.accepted, verified.consumed);
            }
        }
        decode
            .activity
            .record(block.predicted, block.depth, verified.accepted);
        Ok((verified.consumed, verified.next))
    }

    pub(in crate::serve::api) fn report(&self, slot: usize, decode: &Decode) {
        tracing::info!(
            slot,
            prompt = decode.prompt_tokens,
            delivered = decode.generated.len(),
            predicted = decode.activity.predicted,
            proposed = decode.activity.proposed,
            accepted = decode.activity.accepted,
            copied = decode.activity.copied,
            copy_hits = decode.activity.copy_hits,
            plain = decode.activity.plain,
            lengths = ?self.rounds.lengths,
            proposed_at = ?self.rounds.proposed_at,
            accepted_at = ?self.rounds.accepted_at,
            draft_us = self.rounds.draft.as_micros() as u64,
            verify_us = self.rounds.verify.as_micros() as u64,
            "Flash-1017 joint DSpark target-draw matching"
        );
    }
}

impl Decode {
    pub(in crate::serve::api) fn publish(
        &mut self,
        events: Option<&mpsc::Sender<GenerationEvent>>,
    ) -> Result<()> {
        self.report_ui();
        self.output.publish(events)
    }
}
