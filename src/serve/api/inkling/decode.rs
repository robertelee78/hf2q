use super::request::Request;
use crate::core::inkling_encoding::{
    Channel, Event, InklingTokenizer, Output, Parser, ASSISTANT, CALL, END, EOS, ORDINARY, TEXT,
    THINK, TOKENS,
};
use crate::core::token_noise::Dice;
use crate::serve::{
    api::{
        grammar::{
            mask, parse_with_token_resolver,
            request::{RequestVocabulary, Resolution},
            Grammar, GrammarRuntime, GretType, ParseError,
        },
        sse::{DeltaKind, GenerationEvent},
    },
    sampler_pure::{self, sample_token, SAMPLING_EPS},
};
use anyhow::{bail, ensure, Context, Result};
use std::{collections::HashMap, sync::Arc};
mod overlap;
pub(super) use overlap::Worker as MaskWorker;

pub(super) struct Vocabulary {
    pub tokenizer: InklingTokenizer,
    pub(super) bytes: Arc<Vec<Vec<u8>>>,
    invalid_lead: Vec<usize>,
    incomplete: Vec<(usize, usize)>,
    nul: Vec<usize>,
}

/// Called only for a valid but incomplete UTF-8 prefix.
fn missing_bytes(bytes: &[u8], error: std::str::Utf8Error) -> usize {
    let tail = &bytes[error.valid_up_to()..];
    tail[0].leading_ones() as usize - tail.len()
}

impl Vocabulary {
    pub fn new(tokenizer: InklingTokenizer) -> Result<Self> {
        let mut bytes = Vec::with_capacity(TOKENS as usize);
        let mut invalid_lead = Vec::new();
        let mut incomplete = Vec::new();
        let mut nul = Vec::new();
        for id in 0..ORDINARY {
            let piece = tokenizer.decode_bytes(&[id])?;
            if let Err(e) = std::str::from_utf8(&piece) {
                if e.error_len().is_some() {
                    invalid_lead.push(id as usize);
                } else {
                    incomplete.push((id as usize, missing_bytes(&piece, e)));
                }
            }
            if piece.contains(&0) {
                nul.push(id as usize);
            }
            bytes.push(piece);
        }
        for id in ORDINARY..TOKENS {
            bytes.push(tokenizer.decode_bytes(&[id])?);
        }
        Ok(Self {
            tokenizer,
            bytes: Arc::new(bytes),
            invalid_lead,
            incomplete,
            nul,
        })
    }
}

impl RequestVocabulary for Vocabulary {
    fn resolve(&self, text: &str) -> Result<Resolution, String> {
        // Generation controls can never be requested as output data, even
        // by a textual grammar terminal or a lazy token trigger.
        if text.as_bytes().contains(&0)
            || self.bytes[ORDINARY as usize..]
                .iter()
                .any(|b| b == text.as_bytes())
        {
            return Err("Inkling protocol or NUL token is not ordinary output".into());
        }
        let ids = self.tokenizer.ordinary(text).map_err(|e| e.to_string())?;
        Ok(match ids.as_slice() {
            [id] => Resolution::Single(*id),
            _ => Resolution::Other(ids.len()),
        })
    }

    fn contains_id(&self, id: u32) -> bool {
        id < ORDINARY && !self.bytes[id as usize].contains(&0)
    }

    fn validate_ids(&self, grammar: &Grammar) -> Result<(), ParseError> {
        for element in grammar.rules.iter().flatten() {
            let valid = match element.ty {
                GretType::Token | GretType::TokenNot | GretType::TokenSetMember => {
                    self.contains_id(element.value)
                }
                _ => true,
            };
            if !valid {
                return Err(ParseError {
                    offset: 0,
                    message: format!("invalid Inkling output token {}", element.value),
                });
            }
        }
        Ok(())
    }

    fn parse_grammar(&self, source: &str) -> Result<Grammar, ParseError> {
        let grammar = parse_with_token_resolver(source, |text| match self.resolve(text)? {
            Resolution::Single(id) => Ok(id),
            Resolution::Other(n) => Err(format!("expected one Inkling token, resolved {n}")),
        })?;
        self.validate_ids(&grammar)?;
        Ok(grammar)
    }
}

#[derive(Default)]
struct Text(String);

impl Text {
    /// S1 has already assembled complete Unicode. Retain only the longest
    /// possible stop prefix, and never leak bytes after a match in this token.
    fn push(&mut self, piece: &str, stop: &[String], flush: bool) -> (String, bool) {
        if stop.is_empty() && self.0.is_empty() {
            return (piece.to_owned(), false);
        }
        self.0.push_str(piece);
        if let Some(at) = stop.iter().filter_map(|s| self.0.find(s)).min() {
            self.0.truncate(at);
            return (std::mem::take(&mut self.0), true);
        }
        if !flush {
            let keep = stop
                .iter()
                .map(|s| {
                    (1..s.len().min(self.0.len() + 1))
                        .rev()
                        .find(|&n| self.0.as_bytes().ends_with(&s.as_bytes()[..n]))
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            if keep > 0 {
                let tail = self.0.split_off(self.0.len() - keep);
                return (std::mem::replace(&mut self.0, tail), false);
            }
        }
        (std::mem::take(&mut self.0), false)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Start,
    Header,
    Thinking,
    Text,
    Call,
}

pub(super) struct Decode<'a> {
    pub vocab: &'a Vocabulary,
    parser: Parser<'a>,
    phase: Phase,
    author: Vec<u32>,
    thought: bool,
    answered: bool,
    active: Option<GrammarRuntime>,
    lookahead: overlap::Lookahead,
    text: Text,
    pending_utf8: Vec<u8>,
    calls: usize,
    allowed: Vec<(usize, f32)>,
    counts: HashMap<u32, usize>,
    pub generated: Vec<u32>,
    pub reasoning: usize,
}

impl<'a> Decode<'a> {
    pub fn new(req: &Request, vocab: &'a Vocabulary) -> Self {
        Self {
            vocab,
            parser: Parser::new(&vocab.tokenizer, req.prior_calls),
            phase: Phase::Start,
            author: Vec::new(),
            thought: false,
            answered: false,
            active: None,
            lookahead: Default::default(),
            text: Text::default(),
            pending_utf8: Vec::new(),
            calls: 0,
            allowed: Vec::with_capacity(2 + req.constraints.tools.len()),
            counts: HashMap::new(),
            generated: Vec::new(),
            reasoning: 0,
        }
    }

    /// Guesses belong to a body, never a forced protocol transition. Keep the
    /// thinking/output limits outside the block rather than learning from them.
    pub(super) fn draft_limit(&self, req: &Request, wanted: usize) -> usize {
        let remaining = req.sampling.max_tokens.saturating_sub(self.generated.len());
        let body = match self.phase {
            Phase::Thinking => req.budget.saturating_sub(self.reasoning),
            Phase::Text | Phase::Call => usize::MAX,
            Phase::Start | Phase::Header => 0,
        };
        if self.active.as_ref().is_some_and(GrammarRuntime::is_terminally_accepted) {
            return 0;
        }
        wanted.min(body).min(remaining)
    }

    fn mask_plain(&self, logits: &mut [f32], remaining: usize) {
        if self.pending_utf8.is_empty() {
            for &id in &self.vocab.invalid_lead {
                logits[id] = f32::NEG_INFINITY;
            }
            // Leave enough single-byte continuations before a forced END.
            if remaining < 4 {
                for &(id, missing) in &self.vocab.incomplete {
                    if missing >= remaining {
                        logits[id] = f32::NEG_INFINITY;
                    }
                }
            }
        } else {
            logits[END as usize] = f32::NEG_INFINITY;
            let mut probe = self.pending_utf8.clone();
            for (id, value) in logits[..ORDINARY as usize].iter_mut().enumerate() {
                let piece = &self.vocab.bytes[id];
                if piece[0] & 0xc0 != 0x80 {
                    *value = f32::NEG_INFINITY;
                    continue;
                }
                probe.truncate(self.pending_utf8.len());
                probe.extend_from_slice(piece);
                if let Err(e) = std::str::from_utf8(&probe) {
                    if e.error_len().is_some() || missing_bytes(&probe, e) >= remaining {
                        *value = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }

    fn select(&mut self, req: &Request, logits: &mut [f32]) -> Result<u32> {
        ensure!(logits.len() == TOKENS as usize, "Inkling head width");
        for &(id, delta) in &req.bias {
            logits[id] += delta;
        }
        for (&id, &count) in &self.counts {
            logits[id as usize] -= req.frequency * count as f32 + req.presence;
        }
        let rules = &req.constraints;
        self.allowed.clear();
        let mut allow = |id: u32| self.allowed.push((id as usize, logits[id as usize]));
        let mut ordinary = false;
        match self.phase {
            Phase::Start => {
                if self.answered || self.calls > 0 {
                    allow(EOS);
                }
                if (!self.answered && self.calls == 0) || !rules.tools.is_empty() {
                    allow(ASSISTANT);
                }
            }
            Phase::Header => {
                if self.author.is_empty() && self.calls == 0 && !self.answered {
                    // Budget counts data, not channel framing. Even at effort
                    // zero the native first header can be THINK. Preserve that
                    // choice if the transition fits; Thinking then permits END
                    // alone and `thought` prevents a second empty frame.
                    if !self.thought && req.sampling.max_tokens >= 8 {
                        allow(THINK);
                    }
                    if !rules.required {
                        allow(TEXT);
                    }
                }
                for tool in &rules.tools {
                    if let Some(tail) = tool.author.strip_prefix(self.author.as_slice()) {
                        allow(tail.first().copied().unwrap_or(CALL));
                    }
                }
            }
            Phase::Thinking | Phase::Text | Phase::Call => {
                allow(END);
                ordinary = self.phase != Phase::Thinking || self.reasoning < req.budget;
            }
        }
        let first_masked = if ordinary { ORDINARY as usize } else { 0 };
        logits[first_masked..].fill(f32::NEG_INFINITY);
        for &(index, score) in &self.allowed {
            logits[index] = score;
        }
        let p = &req.sampling;
        let shared = self.noise(req);
        if let Some(grammar) = &self.active {
            for &id in &self.vocab.nul {
                logits[id] = f32::NEG_INFINITY;
            }
            if grammar.is_awaiting_trigger() {
                self.mask_plain(logits, usize::MAX);
            }
            if p.temperature < SAMPLING_EPS {
                let id = mask::sample_greedy_valid_token(
                    logits,
                    &self.generated,
                    p.repetition_penalty,
                    grammar,
                    &self.vocab.bytes,
                    &[END],
                );
                ensure!(
                    logits[id as usize].is_finite(),
                    "no legal grammar continuation"
                );
                return Ok(id);
            }
            if !shared && !self.lookahead.apply(logits) {
                mask::mask_invalid_tokens_with_eog(grammar, &self.vocab.bytes, &[END], logits);
            }
        } else if ordinary {
            let remaining = if self.phase == Phase::Thinking {
                req.budget - self.reasoning
            } else {
                usize::MAX
            };
            self.mask_plain(logits, remaining);
        }
        ensure!(
            logits.iter().any(|v| v.is_finite()),
            "empty Inkling support"
        );
        let id = if shared {
            self.draw(p, logits)?
        } else {
            sample_token(logits, p, &self.generated)
        };
        ensure!(logits[id as usize].is_finite(), "masked Inkling token");
        Ok(id)
    }

    /// Whether draws add noise instead of ordering the whole vocabulary. Low
    /// temperatures and unbounded penalties make scores too large to add noise
    /// to exactly; in a grammar that names tokens the mask refuses more than a
    /// single probe does; and the log of removed probability needs the mask.
    fn noise(&self, req: &Request) -> bool {
        let p = &req.sampling;
        p.temperature >= 0.05
            && (p.repetition_penalty, req.frequency, req.presence) == (1., 0., 0.)
            && sampler_pure::temperature_only(p, TOKENS as usize)
            && mask::zt_log_path().is_none()
            && !self.active.as_ref().is_some_and(|runtime| {
                let mut elements = runtime.grammar.rules.iter().flatten();
                elements.any(|e| {
                    matches!(
                        e.ty,
                        GretType::Token
                            | GretType::TokenNot
                            | GretType::TokenAny
                            | GretType::TokenNotSet
                    )
                })
            })
    }

    /// The largest score plus noise is a draw from the softmax of whatever
    /// is allowed, so the grammar is asked about the best tokens alone.
    fn draw(&self, p: &sampler_pure::SamplingParams, logits: &[f32]) -> Result<u32> {
        let dice = Dice {
            seed: p.seed.context("unseeded Inkling draw")?,
            index: self.generated.len(),
            temperature: p.temperature as f32,
        };
        let mut scores = logits.to_vec();
        sampler_pure::perturb(&mut scores, p.temperature, &dice.row(0, logits.len()));
        Ok(match &self.active {
            Some(grammar) => mask::sample_greedy_valid_token(
                &mut scores,
                &self.generated,
                1.,
                grammar,
                &self.vocab.bytes,
                &[END],
            ),
            None => sampler_pure::sample_greedy(&scores),
        })
    }

    pub fn step(
        &mut self,
        req: &mut Request,
        logits: &mut [f32],
        mut emit: impl FnMut(GenerationEvent) -> Result<()>,
    ) -> Result<(u32, Option<&'static str>)> {
        let id = self.select(req, logits)?;
        // Validate a lazy trigger and its replay before publishing the token.
        if let Some(g) = &mut self.active {
            if id == END {
                ensure!(g.accept_eog(), "incomplete Inkling body");
            } else {
                ensure!(
                    g.accept_token(id, &self.vocab.bytes[id as usize]),
                    "invalid Inkling grammar transition"
                );
                if !g.is_awaiting_trigger() {
                    self.pending_utf8.clear();
                }
            }
        }
        if id != EOS {
            self.generated.push(id);
            if req.frequency != 0. || req.presence != 0. {
                *self.counts.entry(id).or_default() += 1;
            }
        }
        let limit = self.generated.len() == req.sampling.max_tokens;
        let mut stopped = false;
        let mut emitted = Ok(());
        // A regex may replay any suffix, including an earlier token. Hold
        // the bounded preamble until successful replay or an untriggered end.
        // Token-only triggers cannot replay past pieces and stream normally.
        let hold = req.constraints.replay_preamble
            && self
                .active
                .as_ref()
                .is_some_and(GrammarRuntime::is_awaiting_trigger);
        self.parser.feed(&[id], |event| match event {
            Event::Delta(channel, piece) => {
                let (kind, text) = match channel {
                    Channel::Thinking => (DeltaKind::Reasoning, piece.to_owned()),
                    Channel::Text if hold => {
                        self.text.0.push_str(piece);
                        return;
                    }
                    Channel::Text => {
                        let (text, hit) = self.text.push(piece, &req.stop, false);
                        stopped = hit;
                        (DeltaKind::Content, text)
                    }
                };
                if !text.is_empty() {
                    emitted = emit(GenerationEvent::Delta { kind, text });
                }
            }
            Event::Complete {
                message: Output::InvokeTool { arguments, .. },
                ..
            } => {
                emitted = emit(GenerationEvent::ToolCallDelta {
                    index: self.calls - 1,
                    id: None,
                    call_type: None,
                    name: None,
                    arguments: Some(arguments),
                });
            }
            Event::Complete {
                message: Output::InvokeText { .. },
                ..
            } => emitted = Err(anyhow::anyhow!("text invocation is not JSON")),
            Event::Complete { .. } => (),
        })?;
        emitted?;
        match id {
            ASSISTANT => self.phase = Phase::Header,
            THINK => self.phase = Phase::Thinking,
            TEXT => {
                self.active = req.constraints.output.take();
                self.phase = Phase::Text;
            }
            CALL => {
                let tool = req
                    .constraints
                    .tools
                    .iter()
                    .find(|tool| tool.author == self.author)
                    .context("undeclared Inkling author")?;
                self.active = Some(tool.initial.clone());
                let (id, name) = self.parser.tool_header()?;
                emit(GenerationEvent::ToolCallDelta {
                    index: self.calls,
                    id: Some(id),
                    call_type: Some("function".into()),
                    name: Some(name),
                    arguments: None,
                })?;
                self.calls += 1;
                self.author.clear();
                self.phase = Phase::Call;
            }
            END => {
                self.active = None;
                self.thought |= self.phase == Phase::Thinking;
                self.answered |= self.phase == Phase::Text;
                self.phase = Phase::Start;
            }
            EOS => (),
            _ if self.phase == Phase::Header => self.author.push(id),
            _ if id < ORDINARY => {
                if self
                    .active
                    .as_ref()
                    .is_none_or(GrammarRuntime::is_awaiting_trigger)
                {
                    let piece = &self.vocab.bytes[id as usize];
                    self.pending_utf8.extend_from_slice(piece);
                    let valid = std::str::from_utf8(&self.pending_utf8)
                        .map_or_else(|e| e.valid_up_to(), str::len);
                    self.pending_utf8.drain(..valid);
                }
                if self.phase == Phase::Thinking {
                    self.reasoning += 1;
                }
            }
            _ => bail!("unexpected control"),
        }
        if (id == END || limit) && !self.text.0.is_empty() {
            let (text, _) = self.text.push("", &req.stop, true);
            emit(GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text,
            })?;
        }
        // Each closed call is already on the wire. A budget cut inside a
        // later call leaves only its header and finishes with `length`.
        let finish = if self.calls > 0
            && (id == EOS || (id == END && (!req.constraints.parallel || limit)))
        {
            Some("tool_calls")
        } else if stopped || id == EOS {
            Some("stop")
        } else if limit {
            Some("length")
        } else {
            None
        };
        Ok((id, finish))
    }
}

#[test]
fn stop_across_unicode_chunks_does_not_swallow_a_terminal_prefix() {
    let stops = ["東京!".to_owned(), "京都".to_owned()];
    let mut text = Text::default();
    assert_eq!(text.push("go 東", &stops, false), ("go ".into(), false));
    assert_eq!(text.push("京", &stops, false), (String::new(), false));
    assert_eq!(
        text.push("都 not public", &stops, false),
        ("東".into(), true)
    );
    assert_eq!(text.push("東京", &stops, false), (String::new(), false));
    assert_eq!(text.push("", &stops, true), ("東京".into(), false));
}
