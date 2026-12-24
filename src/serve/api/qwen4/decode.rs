use super::{request::Request, Vocabulary};
use crate::core::qwen4_encoding::{BASE, CALL, END_CALL, END_THINK, EOS, VOCAB};
use crate::serve::{
    api::{
        grammar::{mask, GrammarRuntime},
        sse::{DeltaKind, GenerationEvent},
        tool_call_id::next_tool_call_id,
    },
    sampler_pure::{apply_repetition_penalty, sample_best, sample_token, SAMPLING_EPS},
};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;

/// Delay only an incomplete UTF-8 tail or a possible stop prefix. A marker
/// split across arbitrary BPE boundaries must never have reached the client.
/// The number counts the bytes that a stop dropped.
#[derive(Default)]
struct Text(Vec<u8>, usize);

impl Text {
    fn push(&mut self, piece: &[u8], stops: &[String], flush: bool) -> (Option<String>, bool) {
        self.0.extend_from_slice(piece);
        let hit = stops
            .iter()
            .filter_map(|s| self.0.windows(s.len()).position(|w| w == s.as_bytes()))
            .min();
        let n = if let Some(end) = hit {
            end
        } else if flush {
            self.0.len()
        } else {
            let hold = stops
                .iter()
                .map(|s| {
                    (1..s.len().min(self.0.len() + 1))
                        .rev()
                        .find(|&n| self.0.ends_with(&s.as_bytes()[..n]))
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            let mut n = self.0.len() - hold;
            if let Err(e) = std::str::from_utf8(&self.0[..n]) {
                if e.error_len().is_none() {
                    n = e.valid_up_to();
                }
            }
            n
        };
        let text = (n != 0).then(|| String::from_utf8_lossy(&self.0[..n]).into_owned());
        if hit.is_some() {
            self.1 = self.0.len() - n;
            self.0.clear();
        } else {
            self.0.drain(..n);
        }
        (text, hit.is_some())
    }
}

#[test]
fn split_utf8_overlapping_stops_and_short_terminal_prefix() {
    let mut text = Text::default();
    let stops = ["END!".into(), "END?".into()];
    let mut output = String::new();
    for &byte in "東京 ENDE".as_bytes() {
        let (chunk, stopped) = text.push(&[byte], &stops, false);
        assert!(!stopped);
        if let Some(chunk) = chunk {
            output.push_str(&chunk);
        }
    }
    assert_eq!(output, "東京 END");
    assert_eq!(text.push(b"ND!discarded", &stops, false), (None, true));
    assert_eq!(text.push(b"xEN", &stops, false), (Some("x".into()), false));
    assert_eq!(text.push(&[], &stops, true), (Some("EN".into()), false));
}

pub(super) struct Decode {
    pub req: Request,
    text: Text,
    call: Option<GrammarRuntime>,
    body: Vec<u8>,
    header_sent: bool,
    calls: usize,
    counts: HashMap<u32, usize>,
    pub generated: Vec<u32>,
    pub reasoning: usize,
}

impl Decode {
    pub fn new(req: Request) -> Self {
        Self {
            req,
            text: Text::default(),
            call: None,
            body: Vec::new(),
            header_sent: false,
            calls: 0,
            counts: HashMap::new(),
            generated: Vec::new(),
            reasoning: 0,
        }
    }

    /// Tokens whose output has gone out whole: not those that a stop dropped,
    /// nor those of a call that was cut, although its name may be out.
    pub fn delivered(&self, vocab: &Vocabulary) -> usize {
        let cut = self.call.is_some();
        let mut lost = if cut { self.body.len() } else { self.text.0.len() + self.text.1 };
        let mut n = self.generated.len();
        while lost > 0 && n > 0 {
            n -= 1;
            lost = lost.saturating_sub(vocab.bytes[self.generated[n] as usize].len());
        }
        // The token that opened the call.
        n - usize::from(cut)
    }

    /// One target row. Mask the ID protocol as well as the byte grammar
    /// *before* either greedy selection or top-k/top-p sampling. A call's
    /// only legal EOG is END_CALL, never either conversation EOS.
    fn select(&self, vocab: &Vocabulary, logits: &mut [f32]) -> Result<u32> {
        ensure!(
            logits.len() == VOCAB as usize,
            "Qwen4 logits width mismatch"
        );
        ensure!(
            // Keep this reduction vectorizable. Masks, unlike raw logits,
            // can contain negative infinity.
            logits.iter().fold(true, |ok, x| {
                ok & (x.is_finite() | (*x == f32::NEG_INFINITY))
            }),
            "invalid Qwen4 logits"
        );
        for &(id, bias) in &self.req.bias {
            logits[id] += bias;
        }
        for (&id, &count) in &self.counts {
            logits[id as usize] -= self.req.frequency * count as f32 + self.req.presence;
        }
        let reserved = &mut logits[BASE as usize..];
        let eos = EOS.map(|id| reserved[(id - BASE) as usize]);
        let open = reserved[(CALL - BASE) as usize];
        let close = reserved[(END_CALL - BASE) as usize];
        let end_think = reserved[(END_THINK - BASE) as usize];
        reserved.fill(f32::NEG_INFINITY);
        let mut constraint: Option<(&GrammarRuntime, &[u32])> = None;
        if self.req.thinking {
            if self.req.budget == Some(self.reasoning) {
                logits[..BASE as usize].fill(f32::NEG_INFINITY);
            } else if self.req.budget == Some(self.reasoning + 1) {
                // The template trims the thinking the client sends back, so
                // a cut after white space would lose the saved state.
                for &id in &vocab.spaced {
                    logits[id] = f32::NEG_INFINITY;
                }
            }
            logits[END_THINK as usize] = end_think;
        } else if let Some(call) = self.call.as_ref() {
            logits[END_CALL as usize] = close;
            constraint = Some((call, &[END_CALL]));
        } else {
            let required = self.calls == 0 && self.req.tools.as_ref().is_some_and(|t| t.required);
            if required || self.calls != 0 {
                logits[..BASE as usize].fill(f32::NEG_INFINITY);
            }
            if !required {
                for (id, value) in EOS.into_iter().zip(eos) {
                    logits[id as usize] = value;
                }
            }
            if self
                .req
                .tools
                .as_ref()
                .is_some_and(|t| self.calls == 0 || t.parallel)
            {
                logits[CALL as usize] = open;
            }
            if let Some(output) = self.req.output.as_ref() {
                constraint = Some((output, &EOS));
            }
        }
        let params = &self.req.sampling;
        if let Some((runtime, eog)) = constraint {
            for &id in &vocab.nul {
                logits[id] = f32::NEG_INFINITY;
            }
            if params.temperature < SAMPLING_EPS {
                let id = mask::sample_greedy_valid_token(
                    logits,
                    &self.generated,
                    params.repetition_penalty,
                    runtime,
                    &vocab.bytes,
                    eog,
                );
                ensure!(
                    logits[id as usize].is_finite(),
                    "no legal Qwen4 grammar continuation"
                );
                return Ok(id);
            }
        }
        // The penalty changes the order that top-k sees. A masked token stays
        // masked, so it may come before the grammar's mask.
        let mut params = params.clone();
        if params.repetition_penalty != 1.0 && (0.01..=100.0).contains(&params.repetition_penalty) {
            apply_repetition_penalty(logits, &self.generated, params.repetition_penalty);
            params.repetition_penalty = 1.0;
        }
        let short = params.temperature >= SAMPLING_EPS
            && (1..=256).contains(&params.top_k)
            && params.repetition_penalty == 1.0;
        let draw = |constraint, logits: &mut [f32]| {
            let best = mask::best_allowed(constraint, &vocab.bytes, logits, params.top_k);
            best.and_then(|best| sample_best(best, &params, self.generated.len()))
        };
        if let Some(id) = short.then(|| draw(constraint, logits)).flatten() {
            return Ok(id);
        }
        if let Some((runtime, eog)) = constraint {
            mask::mask_invalid_tokens_with_eog(runtime, &vocab.bytes, eog, logits);
            // Often few tokens are left, and then all of them are on the list.
            if let Some(id) = short.then(|| draw(None, logits)).flatten() {
                return Ok(id);
            }
        }
        ensure!(
            logits.iter().any(|v| v.is_finite()),
            "no legal Qwen4 output token"
        );
        let id = sample_token(logits, &params, &self.generated);
        ensure!(
            logits[id as usize].is_finite(),
            "sampled masked Qwen4 token"
        );
        Ok(id)
    }

    fn text(
        &mut self,
        piece: &[u8],
        flush: bool,
        emit: &mut impl FnMut(GenerationEvent) -> Result<()>,
    ) -> Result<bool> {
        // A user stop applies to the answer, never to hidden reasoning.
        let stops = if self.req.thinking {
            &[][..]
        } else {
            self.req.stop.as_slice()
        };
        let (text, stop) = self.text.push(piece, stops, flush);
        if let Some(text) = text {
            let kind = if self.req.thinking {
                DeltaKind::Reasoning
            } else {
                DeltaKind::Content
            };
            emit(GenerationEvent::Delta { kind, text })?;
        }
        Ok(stop)
    }

    /// Returns the token to feed back to the graph and, at most once, a
    /// terminal reason. EOS is not a completion token. Reasoning counts data
    /// IDs only; a split multibyte code point still costs multiple tokens.
    pub fn step(
        &mut self,
        vocab: &Vocabulary,
        logits: &mut [f32],
        mut emit: impl FnMut(GenerationEvent) -> Result<()>,
    ) -> Result<(u32, Option<&'static str>)> {
        let id = self.select(vocab, logits)?;
        if EOS.contains(&id) {
            if let Some(g) = &mut self.req.output {
                ensure!(g.accept_eog(), "premature EOS");
            }
            self.text(&[], true, &mut emit)?;
            return Ok((id, Some(if self.calls > 0 { "tool_calls" } else { "stop" })));
        }
        self.generated.push(id);
        if self.req.presence != 0.0 || self.req.frequency != 0.0 {
            *self.counts.entry(id).or_default() += 1;
        }
        let mut finish = None;
        match id {
            END_THINK => {
                self.text(&[], true, &mut emit)?;
                self.req.thinking = false;
            }
            CALL => {
                self.text(&[], true, &mut emit)?;
                self.call = Some(
                    self.req
                        .tools
                        .as_ref()
                        .context("unexpected call")?
                        .initial
                        .clone(),
                );
            }
            END_CALL => {
                let mut runtime = self.call.take().context("unexpected call close")?;
                ensure!(runtime.accept_eog(), "incomplete Qwen4 function");
                let tools = self.req.tools.as_ref().context("missing tool definition")?;
                let function = tools.parse(&self.body)?;
                self.body.clear();
                // The name is available early, but never publish callable
                // arguments until the complete typed record has validated.
                self.header_sent = false;
                emit(GenerationEvent::ToolCallDelta {
                    index: self.calls,
                    id: None,
                    call_type: None,
                    name: None,
                    arguments: Some(function.arguments),
                })?;
                self.calls += 1;
                if !tools.parallel || self.generated.len() == self.req.sampling.max_tokens {
                    finish = Some("tool_calls");
                }
            }
            _ => {
                let bytes = &vocab.bytes[id as usize];
                if let Some(g) = self.call.as_mut() {
                    ensure!(g.accept_token(id, bytes), "invalid Qwen4 tool continuation");
                    self.body.extend_from_slice(bytes);
                    if !self.header_sent {
                        if let Some(end) = self.body.iter().position(|&b| b == b'>') {
                            let name = std::str::from_utf8(&self.body[..end])?
                                .strip_prefix("\n<function=")
                                .context("invalid Qwen4 function header")?;
                            emit(GenerationEvent::ToolCallDelta {
                                index: self.calls,
                                id: Some(next_tool_call_id()),
                                call_type: Some("function".into()),
                                name: Some(name.into()),
                                arguments: None,
                            })?;
                            self.header_sent = true;
                        }
                    }
                } else {
                    if self.req.thinking {
                        self.reasoning += 1;
                    } else if let Some(g) = &mut self.req.output {
                        ensure!(
                            g.accept_token(id, bytes),
                            "invalid Qwen4 grammar continuation"
                        );
                    }
                    if self.text(bytes, false, &mut emit)? {
                        finish = Some("stop");
                    }
                }
            }
        }
        if finish.is_none() && self.generated.len() == self.req.sampling.max_tokens {
            // A call that is cut here is dropped; finished ones stay.
            self.text(&[], true, &mut emit)?;
            finish = Some("length");
        }
        Ok((id, finish))
    }
}
