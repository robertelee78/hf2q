//! Hold back only undecided stop prefixes, before either delivery path sees
//! them. Native DSML and thinking stay with the registered DeepSeek splitters.

use std::time::{Duration, Instant};

use anyhow::{ensure, Result};
use tokio::sync::mpsc;

use crate::core::deepseek_v41_encoding::{CALLS_START, THINK_END};
use crate::serve::api::engine::SamplingParams;
use crate::serve::api::engine_deepseek4::{
    sampling::{flash1017::close_reasoning, split_reasoning},
    stream::StreamRouter,
};
use crate::serve::api::registry::ModelRegistration;
use crate::serve::api::sse::GenerationEvent;

pub(super) struct Answer {
    pub text: String,
    pub reasoning_text: Option<String>,
    pub reasoning_tokens: Option<usize>,
    pub finish_reason: &'static str,
    pub first_visible: Option<Duration>,
}

pub(super) struct Output<'a> {
    registration: Option<&'a ModelRegistration>,
    stream: Option<(&'a mpsc::Sender<GenerationEvent>, StreamRouter)>,
    raw: String,
    reasoning: Option<ReasoningUsage>,
    stops: &'a [String],
    tool_grammar: bool,
    pending: String,
}

/// A seeded V4.1 span starts in the prompt. Count its generated pieces, not
/// retokenized text, excluding pieces that only spell the closing delimiter.
#[derive(Default)]
struct ReasoningUsage {
    tokens: usize,
    matched: usize,
    delimiter_pieces: usize,
}

impl ReasoningUsage {
    fn observe(&mut self, fragment: &str) {
        if self.matched == THINK_END.len() {
            return;
        }
        let previous = self.matched;
        if let Some(end) = close_reasoning(&mut self.matched, fragment.as_bytes()) {
            if end < THINK_END.len() {
                self.tokens -= self.delimiter_pieces;
            } else if end > THINK_END.len() {
                // The same piece contained reasoning before the whole close.
                self.tokens += 1;
            }
            return;
        }
        self.tokens += 1;
        self.delimiter_pieces = if fragment.is_empty() {
            0 // an incomplete UTF-8 token, never an ASCII delimiter
        } else if self.matched == previous + fragment.len() {
            self.delimiter_pieces + 1
        } else {
            usize::from(self.matched == fragment.len())
        };
    }
}

/// Byte length of the longest suffix that might become `marker` on the
/// next token. Only character boundaries are eligible for publication.
fn partial(text: &str, marker: &str) -> usize {
    text.char_indices()
        .rev()
        .take_while(|&(i, _)| text.len() - i < marker.len())
        .filter(|&(i, _)| marker.starts_with(&text[i..]))
        .last()
        .map_or(0, |(i, _)| text.len() - i)
}

impl<'a> Output<'a> {
    pub(super) fn new(
        params: &'a SamplingParams,
        registration: Option<&'a ModelRegistration>,
        events: Option<&'a mpsc::Sender<GenerationEvent>>,
        started: Instant,
    ) -> Self {
        let seeded = registration.is_some() && params.reasoning_forced_open;
        Self {
            registration,
            stream: events.map(|tx| (tx, StreamRouter::new(registration, seeded, started))),
            raw: String::new(),
            reasoning: seeded.then(ReasoningUsage::default),
            stops: &params.stop_strings,
            tool_grammar: params.tool_call_policy.enforces_body_grammar(),
            pending: String::new(),
        }
    }

    fn emit(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            if let Some((tx, router)) = &mut self.stream {
                // E8 already consumed the token bytes (including merged
                // marker/body pieces). Never trigger a second grammar here.
                router.push(text, text, &mut None, self.registration, tx)?;
            } else {
                self.raw.push_str(text);
            }
        }
        Ok(())
    }

    /// True iff a complete stop was found. Discard both the stop and any
    /// bytes following it in the same piece, including on the streaming path.
    pub(super) fn push(&mut self, fragment: &str) -> Result<bool> {
        if let Some(usage) = &mut self.reasoning {
            usage.observe(fragment);
        }
        self.push_text(fragment)
    }

    // Decoder finalization can produce replacement text for bytes already
    // counted by push. It is not another model token.
    pub(super) fn push_text(&mut self, fragment: &str) -> Result<bool> {
        if fragment.is_empty() {
            return Ok(false);
        }
        if self.stops.is_empty()
            && (!self.tool_grammar || (self.pending.is_empty() && !fragment.contains('<')))
        {
            self.emit(fragment)?;
            return Ok(false);
        }
        let mut pending = std::mem::take(&mut self.pending);
        pending.push_str(fragment);
        let hit = self
            .stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| pending.find(s))
            .min();
        if let Some(at) = hit {
            self.emit(&pending[..at])?;
            return Ok(true);
        }
        let mut keep = self
            .stops
            .iter()
            .map(|s| partial(&pending, s))
            .max()
            .unwrap_or(0);
        if self.tool_grammar {
            // A length cut can fall inside the opener before ToolCallSplitter
            // has entered a call. Do not flush a partial DSML tag as prose.
            keep = keep.max(partial(&pending, CALLS_START));
        }
        let visible = pending.len() - keep;
        self.emit(&pending[..visible])?;
        pending.drain(..visible);
        self.pending = pending;
        Ok(false)
    }

    pub(super) fn finish(mut self, mut finish_reason: &'static str) -> Result<Answer> {
        let length_cut = finish_reason == "length";
        let mut pending = std::mem::take(&mut self.pending);
        if length_cut && self.tool_grammar {
            // A lone '<' is also ordinary code, not yet a native marker.
            let prefix = partial(&pending, CALLS_START);
            if prefix > 1 {
                pending.truncate(pending.len() - prefix);
            }
        }
        self.emit(&pending)?;
        let mut first_visible = None;
        let (text, reasoning_text) = if let Some((tx, mut router)) = self.stream {
            let calls =
                router.finish_with_length_cut(&mut None, self.registration, tx, length_cut)?;
            ensure!(
                calls || finish_reason != "tool_calls",
                "missing DeepSeek-V4.1 tool call"
            );
            if calls && !length_cut {
                finish_reason = "tool_calls";
            }
            first_visible = router.first_visible_at();
            (String::new(), None)
        } else if self.registration.is_some() {
            // The unary handler extracts calls from the native answer, so
            // preserve its DSML bytes after removing the reasoning span.
            split_reasoning(&self.raw, self.registration, self.reasoning.is_some())
        } else {
            (self.raw, None)
        };
        Ok(Answer {
            text,
            reasoning_text,
            reasoning_tokens: self.reasoning.map(|usage| usage.tokens),
            finish_reason,
            first_visible,
        })
    }
}

#[cfg(test)]
mod tests;
