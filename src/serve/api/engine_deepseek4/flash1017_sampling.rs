//! Request-local target selection for the V4.1 graph. Takes one vocabulary
//! row, not a 0731 model or cache. Unary and streaming consumers must both use
//! this transition *before* publishing a token; the stream splitter is not a
//! grammar trigger (it may be several pieces behind the sampler).

use super::{
    accept_grammar_token, accepted_tool_block, grammar_runtime, registry, sample_cpu_logits,
    sampler_config, sampler_pure, validate_grammar_terminal, GrammarKind, GrammarRuntime,
    SamplingParams, TokenLogprobRecord,
};
use crate::core::deepseek_v41_encoding::THINK_END;
use crate::core::token_noise::Dice;
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;

pub(in crate::serve::api) struct Flash1017Sampler<'a> {
    params: &'a SamplingParams,
    eog: &'a [u32],
    state: Flash1017State,
}

/// A worker can move a request between steps without cloning the grammar,
/// vocabulary table or other inputs owned by the request.
pub(in crate::serve::api) struct Flash1017State {
    sampler: sampler_pure::SamplingParams,
    runtime: Option<GrammarRuntime>,
    // A seeded reasoning span is outside *both* the answer language and
    // its optional triggers. Track the prefix of </think> across pieces.
    thinking: Option<usize>,
    close_is_token: bool,
    // Only these pieces can complete a native marker and carry a suffix.
    merged: Vec<usize>,
    counts: HashMap<u32, usize>,
    masked_draws: usize,
    // Shared with the drafter. An unseeded request still gets one identity.
    seed: u64,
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
        Ok(Self {
            params,
            eog,
            state: Flash1017State::new(params)?,
        })
    }

    pub(in crate::serve::api) fn into_state(self) -> Flash1017State {
        self.state
    }

    pub(in crate::serve::api) fn sample(
        &mut self,
        logits: &mut [f32],
        previous: &[u32],
    ) -> Result<(u32, Option<TokenLogprobRecord>)> {
        self.state.sample(self.params, self.eog, logits, previous)
    }

    pub(in crate::serve::api) fn tool_complete(&self) -> bool {
        self.state.tool_complete(self.params)
    }

    pub(in crate::serve::api) fn finish(&self, cause: &str) -> Result<()> {
        self.state.finish(self.params, cause)
    }
}

impl Flash1017State {
    fn new(params: &SamplingParams) -> Result<Self> {
        let runtime = grammar_runtime(params, Some(&registry::DEEPSEEK41))?;
        let thinking = (params.reasoning_forced_open && runtime.is_some()).then_some(0);
        let table = params.token_bytes.as_ref();
        let close_is_token = thinking.is_some()
            && table.is_some_and(|table| table.iter().any(|piece| piece == THINK_END.as_bytes()));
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
            sampler: sampler_config(params),
            runtime,
            thinking,
            close_is_token,
            merged,
            counts: HashMap::new(),
            masked_draws: 0,
            seed: params.seed.unwrap_or_else(|| {
                use std::hash::{BuildHasher, RandomState};
                RandomState::new().hash_one(std::process::id())
            }),
        })
    }

    /// Randomness for the draw at `index`, or none when it is greedy. Logprob
    /// requests keep the ordinary sampler, which reports the raw distribution.
    pub(in crate::serve::api) fn dice(&self, params: &SamplingParams, index: usize) -> Option<Dice> {
        (self.sampler.temperature >= sampler_pure::SAMPLING_EPS && !params.logprobs).then_some(Dice {
            seed: self.seed,
            index,
            temperature: self.sampler.temperature as f32,
        })
    }

    fn sample_shared(
        &self,
        params: &SamplingParams,
        eog: &[u32],
        logits: &mut [f32],
        previous: &[u32],
        dice: Dice,
    ) -> u32 {
        use crate::serve::api::grammar::mask;
        for (&id, &bias) in &params.logit_bias {
            if let Some(logit) = logits.get_mut(id as usize) {
                *logit += bias;
            }
        }
        let noise = dice.row(0, logits.len());
        let sampler = &self.sampler;
        let grammar = self.runtime.as_ref().zip(params.token_bytes.as_ref());
        let penalize = |logits: &mut [f32]| {
            if sampler.repetition_penalty != 1.0 && !previous.is_empty() {
                let penalty = sampler.repetition_penalty;
                sampler_pure::apply_repetition_penalty(logits, previous, penalty);
            }
        };
        if sampler_pure::temperature_only(sampler, logits.len()) {
            penalize(logits);
            sampler_pure::perturb(logits, sampler.temperature, &noise);
            return match grammar {
                Some((runtime, table)) => {
                    mask::sample_greedy_valid_token(logits, previous, 1.0, runtime, table, eog)
                }
                None => sampler_pure::sample_greedy(logits),
            };
        }
        if let Some((runtime, table)) = grammar {
            mask::mask_invalid_tokens_with_eog(runtime, table, eog, logits);
        }
        penalize(logits);
        sampler_pure::sample_truncated(logits, sampler, &noise)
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

    fn mask_boundary(&self, params: &SamplingParams, eog: &[u32], logits: &mut [f32]) -> bool {
        let Some(runtime) = self.runtime.as_ref().filter(|rt| rt.is_awaiting_trigger()) else {
            return false;
        };
        let mut masked = false;
        let table = params.token_bytes.as_ref().unwrap();
        if self.thinking.is_some() {
            for &id in eog {
                logits[id as usize] = f32::NEG_INFINITY;
                masked = true;
            }
        }
        for &id in &self.merged {
            let bytes = &table[id];
            let legal = if let Some(n) = self.thinking {
                let mut n = if self.close_is_token { 0 } else { n };
                let Some(end) = close_reasoning(&mut n, bytes) else {
                    continue;
                };
                Self::after_reasoning(params, &mut runtime.clone(), id as u32, &bytes[end..])
            } else if params.grammar_kind == GrammarKind::ToolCallBodyAuto {
                runtime.clone().accept_token(id as u32, bytes)
            } else {
                continue;
            };
            if !legal {
                logits[id] = f32::NEG_INFINITY;
                masked = true;
            }
        }
        masked
    }

    fn accept(&mut self, params: &SamplingParams, eog: &[u32], id: u32) -> Result<()> {
        let table = params.token_bytes.as_deref().map(Vec::as_slice);
        if let Some(matched) = self.thinking.as_mut() {
            let bytes = table
                .and_then(|t| t.get(id as usize))
                .context("missing V4.1 reasoning piece")?;
            ensure!(
                !bytes.is_empty() && bytes[0] != 0 && !eog.contains(&id),
                "invalid V4.1 reasoning token {id}"
            );
            if self.close_is_token {
                // Spelled by several tokens, the mark is text in the thinking.
                *matched = 0;
            }
            if let Some(end) = close_reasoning(matched, bytes) {
                self.thinking = None;
                ensure!(
                    Self::after_reasoning(
                        params,
                        self.runtime.as_mut().unwrap(),
                        id,
                        &bytes[end..]
                    ),
                    "invalid V4.1 answer after reasoning"
                );
            }
        } else {
            accept_grammar_token(&mut self.runtime, table, eog, id)?;
        }
        if params.frequency_penalty != 0.0 || params.presence_penalty != 0.0 {
            *self.counts.entry(id).or_default() += 1;
        }
        Ok(())
    }

    /// Without a grammar nothing follows the thinking, so look for its end.
    fn still_thinks(&self, params: &SamplingParams, previous: &[u32]) -> bool {
        self.thinking.is_some()
            || self.runtime.is_none()
                && params
                    .reasoning_close_tokens
                    .as_ref()
                    .is_some_and(|end| !previous.windows(end.len()).any(|w| w == &end[..]))
    }

    /// `previous` is the generated suffix only, excluding prompt and cache
    /// hits. Forced reasoning-close tokens consume no random draw.
    pub(in crate::serve::api) fn sample(
        &mut self,
        params: &SamplingParams,
        eog: &[u32],
        logits: &mut [f32],
        previous: &[u32],
    ) -> Result<(u32, Option<TokenLogprobRecord>)> {
        ensure!(
            params
                .token_bytes
                .as_ref()
                .is_none_or(|t| t.len() == logits.len())
                && eog.iter().all(|&id| (id as usize) < logits.len()),
            "V4.1 vocabulary does not match logits"
        );
        if let Some(limit) = params.thinking_token_budget {
            let past = previous.len().checked_sub(limit);
            if let Some(offset) = past.filter(|_| self.still_thinks(params, previous)) {
                let &id = params
                    .reasoning_end_tokens
                    .as_ref()
                    .and_then(|ids| ids.get(offset))
                    .context("missing V4.1 reasoning close sequence")?;
                self.accept(params, eog, id)?;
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
        let boundary_masked = self.mask_boundary(params, eog, logits);
        let grammar_masked = self
            .runtime
            .as_ref()
            .is_some_and(|rt| !rt.is_awaiting_trigger());
        let dice = self.dice(params, previous.len());
        let (id, record) = if let Some(dice) = dice {
            (self.sample_shared(params, eog, logits, previous, dice), None)
        } else {
            sample_cpu_logits(
                logits,
                params,
                &self.sampler,
                previous,
                self.runtime.as_ref(),
                eog,
            )?
        };
        // The shared sampler's all-minus-infinity fallback is not a token.
        ensure!(
            logits.get(id as usize).is_some_and(|v| v.is_finite()),
            "no finite V4.1 grammar candidate"
        );
        self.accept(params, eog, id)?;
        self.masked_draws += usize::from(boundary_masked || grammar_masked);
        Ok((id, record))
    }

    pub(in crate::serve::api) fn masked_draws(&self) -> usize {
        self.masked_draws
    }

    pub(in crate::serve::api) fn grammar_label(&self, params: &SamplingParams) -> &'static str {
        if self.runtime.is_none() {
            "none"
        } else {
            match params.grammar_kind {
                GrammarKind::ResponseFormat => "response_format",
                GrammarKind::ToolCallBodyAuto | GrammarKind::ToolCallBodyRequired => "tools",
            }
        }
    }

    pub(in crate::serve::api) fn tool_complete(&self, params: &SamplingParams) -> bool {
        // V4.1 repeats invokes *inside* one block. Only the outer close
        // accepts the grammar, even when several calls are allowed.
        accepted_tool_block(params, self.runtime.as_ref())
    }

    pub(in crate::serve::api) fn finish(&self, params: &SamplingParams, cause: &str) -> Result<()> {
        ensure!(
            cause == "length" || self.thinking.is_none(),
            "V4.1 reasoning did not close before {cause}"
        );
        validate_grammar_terminal(self.runtime.as_ref(), params.grammar_kind, cause)
    }
}
