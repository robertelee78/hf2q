//! Request-local DSpark state for a cooperative worker. Neighbours and their
//! prefill times must never influence the width of another client's verifier.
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

#[derive(Default)]
pub(in crate::serve::api) struct JointSpec {
    policy: Policy,
    rounds: Rounds,
}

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
        block.predicted = true;
        block.depth = depth;
        Ok(block)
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
            block.depth = self.policy.choose(confidence);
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
