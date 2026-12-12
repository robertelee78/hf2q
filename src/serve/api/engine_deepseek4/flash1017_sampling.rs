//! Request-local target selection for the V4.1 graph. Takes one vocabulary
//! row, not a 0731 model or cache. Unary and streaming consumers must both use
//! this transition *before* publishing a token; the stream splitter is not a
//! grammar trigger (it may be several pieces behind the sampler).

use super::{
    accept_grammar_token, accepted_single_tool_call_is_terminal, grammar_runtime, registry,
    sample_cpu_logits, sampler_config, sampler_pure, validate_grammar_terminal, GrammarKind,
    GrammarRuntime, SamplingParams, TokenLogprobRecord,
};
use crate::core::deepseek_v41_encoding::THINK_END;
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;

pub(in crate::serve::api) struct Flash1017Sampler<'a> {
    params: &'a SamplingParams,
    eog: &'a [u32],
    sampler: sampler_pure::SamplingParams,
    runtime: Option<GrammarRuntime>,
    // A seeded reasoning span is outside *both* the answer language and
    // its optional triggers. Track the prefix of </think> across pieces.
    thinking: Option<usize>,
    // Only these pieces can complete a native marker and carry a suffix.
    merged: Vec<usize>,
    counts: HashMap<u32, usize>,
}

/// The registered close has exactly one '<', at byte zero, so a mismatch
/// can restart only at that byte. Return the unconsumed answer suffix.
pub(in crate::serve::api) fn close_reasoning(matched: &mut usize, bytes: &[u8]) -> Option<usize> {
    let marker = THINK_END.as_bytes();
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == marker[*matched] {
            *matched += 1;
            if *matched == marker.len() {
                return Some(i + 1);
            }
        } else {
            *matched = usize::from(byte == marker[0]);
        }
    }
    None
}

impl<'a> Flash1017Sampler<'a> {
    pub(in crate::serve::api) fn new(params: &'a SamplingParams, eog: &'a [u32]) -> Result<Self> {
        let runtime = grammar_runtime(params, Some(&registry::DEEPSEEK41))?;
        let thinking = (params.reasoning_forced_open && runtime.is_some()).then_some(0);
        let mut merged = Vec::new();
        if runtime
            .as_ref()
            .is_some_and(GrammarRuntime::is_awaiting_trigger)
        {
            for (id, piece) in params.token_bytes.as_ref().unwrap().iter().enumerate() {
                if piece.len() > 1 && piece[..piece.len() - 1].contains(&b'>') {
                    merged.push(id);
                }
            }
        }
        Ok(Self {
            params,
            eog,
            sampler: sampler_config(params),
            runtime,
            thinking,
            merged,
            counts: HashMap::new(),
        })
    }

    fn after_reasoning(
        params: &SamplingParams,
        runtime: &mut GrammarRuntime,
        id: u32,
        suffix: &[u8],
    ) -> bool {
        // AUTO and caller triggers still have to match, now in answer text.
        if params.grammar_kind != GrammarKind::ToolCallBodyAuto && params.grammar_lazy.is_none() {
            runtime.trigger();
        }
        // A marker-only piece is not a token terminal of the answer.
        suffix.is_empty() || runtime.accept_token(id, suffix)
    }

    fn mask_boundary(&self, logits: &mut [f32]) {
        let Some(runtime) = self.runtime.as_ref().filter(|rt| rt.is_awaiting_trigger()) else {
            return;
        };
        let table = self.params.token_bytes.as_ref().unwrap();
        if self.thinking.is_some() {
            for &id in self.eog {
                logits[id as usize] = f32::NEG_INFINITY;
            }
        }
        for &id in &self.merged {
            let bytes = &table[id];
            let legal = if let Some(mut n) = self.thinking {
                let Some(end) = close_reasoning(&mut n, bytes) else {
                    continue;
                };
                Self::after_reasoning(self.params, &mut runtime.clone(), id as u32, &bytes[end..])
            } else if self.params.grammar_kind == GrammarKind::ToolCallBodyAuto {
                runtime.clone().accept_token(id as u32, bytes)
            } else {
                continue;
            };
            if !legal {
                logits[id] = f32::NEG_INFINITY;
            }
        }
    }

    fn accept(&mut self, id: u32) -> Result<()> {
        let table = self.params.token_bytes.as_deref().map(Vec::as_slice);
        if let Some(matched) = self.thinking.as_mut() {
            let bytes = table
                .and_then(|t| t.get(id as usize))
                .context("missing V4.1 reasoning piece")?;
            ensure!(
                !bytes.is_empty() && bytes[0] != 0 && !self.eog.contains(&id),
                "invalid V4.1 reasoning token {id}"
            );
            if let Some(end) = close_reasoning(matched, bytes) {
                self.thinking = None;
                ensure!(
                    Self::after_reasoning(
                        self.params,
                        self.runtime.as_mut().unwrap(),
                        id,
                        &bytes[end..]
                    ),
                    "invalid V4.1 answer after reasoning"
                );
            }
        } else {
            accept_grammar_token(&mut self.runtime, table, self.eog, id)?;
        }
        if self.params.frequency_penalty != 0.0 || self.params.presence_penalty != 0.0 {
            *self.counts.entry(id).or_default() += 1;
        }
        Ok(())
    }

    /// `previous` is the generated suffix only, excluding prompt and cache
    /// hits. Forced reasoning-close tokens consume no random draw.
    pub(in crate::serve::api) fn sample(
        &mut self,
        logits: &mut [f32],
        previous: &[u32],
    ) -> Result<(u32, Option<TokenLogprobRecord>)> {
        let params = self.params;
        ensure!(
            params
                .token_bytes
                .as_ref()
                .is_none_or(|t| t.len() == logits.len())
                && self.eog.iter().all(|&id| (id as usize) < logits.len()),
            "V4.1 vocabulary does not match logits"
        );
        if let (Some(_), Some(limit)) = (self.thinking, params.thinking_token_budget) {
            if let Some(offset) = previous.len().checked_sub(limit) {
                let &id = params
                    .reasoning_end_tokens
                    .as_ref()
                    .and_then(|ids| ids.get(offset))
                    .context("missing V4.1 reasoning close sequence")?;
                self.accept(id)?;
                return Ok((
                    id,
                    params.logprobs.then(|| TokenLogprobRecord {
                        token_id: id,
                        logprob: 0.0,
                        top: Vec::new(),
                    }),
                ));
            }
        }
        for (&id, &count) in &self.counts {
            logits[id as usize] -=
                params.presence_penalty + params.frequency_penalty * count as f32;
        }
        self.mask_boundary(logits);
        let (id, record) = sample_cpu_logits(
            logits,
            params,
            &self.sampler,
            previous,
            self.runtime.as_ref(),
            self.eog,
        )?;
        // The shared sampler's all-minus-infinity fallback is not a token.
        ensure!(
            logits.get(id as usize).is_some_and(|v| v.is_finite()),
            "no finite V4.1 grammar candidate"
        );
        self.accept(id)?;
        Ok((id, record))
    }

    pub(in crate::serve::api) fn tool_complete(&self) -> bool {
        accepted_single_tool_call_is_terminal(self.params, self.runtime.as_ref())
    }

    pub(in crate::serve::api) fn finish(&self, cause: &str) -> Result<()> {
        ensure!(
            cause == "length" || self.thinking.is_none(),
            "V4.1 reasoning did not close before {cause}"
        );
        validate_grammar_terminal(self.runtime.as_ref(), self.params.grammar_kind, cause)
    }
}
