//! Qwen4's ID protocol, not the compatibility Jinja export. Each `data` call is
//! one ordinary BPE run; only the renderer may introduce a protocol token.
//!
//! E1 follows the original parser's recovery rules for incomplete parameter
//! markup, duplicate keys and text between calls. Parsed syntax is not permission
//! to dispatch a tool. Schema validation belongs to the serving adapter. Raw
//! assistant parsing ends at im_end; generation also stops at endoftext per
//! generation_config.json. Only decoding to text replaces malformed UTF-8;
//! the raw token vocabulary (including grammar input) is always lossless.
mod json;
mod media;
pub(crate) use media::{Layout, Span};
mod parser;
#[cfg(test)]
mod tests;
mod tokenizer;
mod tools;

pub use parser::{Assistant, ToolCall};
pub(crate) use tokenizer::{gguf_vocabulary, json_vocabulary, CALL, END_CALL, END_THINK, THINK};
pub use tokenizer::{Qwen4Tokenizer, BASE, EOS, VOCAB};

use crate::core::written::{self, Written};
use anyhow::{bail, ensure, Context, Result};
pub use json::Json;
use serde::Deserialize;
use std::borrow::Cow;
use tokenizer::*;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Off,
    Low,
    #[default]
    High,
    Xhigh,
}

#[derive(Debug, Deserialize)]
pub struct Chat {
    pub messages: Vec<Json>,
    pub tools: Option<Vec<Json>>,
    pub reasoning_effort: Option<Effort>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub add_generation_prompt: bool,
}

impl Chat {
    pub fn effort(&self) -> Result<Effort> {
        let effort = self
            .reasoning_effort
            .unwrap_or(if self.enable_thinking == Some(false) {
                Effort::Off
            } else {
                Effort::default()
            });
        if let Some(enabled) = self.enable_thinking {
            ensure!(
                enabled != (effort == Effort::Off),
                "conflicting thinking controls"
            );
        }
        Ok(effort)
    }
}

fn field<'a>(v: &'a Json, name: &str) -> &'a Json {
    v.get(name).unwrap_or(&Json::Null)
}

fn text(value: &Json) -> Cow<'_, str> {
    match value {
        Json::String(s) => Cow::Borrowed(s),
        _ => Cow::Owned(value.python_json()),
    }
}

pub(crate) fn space(c: char) -> bool {
    // Python str.strip also includes the four ASCII information separators.
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn reasoning(value: &Json) -> Result<Cow<'_, str>> {
    match value {
        Json::Null => Ok(Cow::Borrowed("")),
        Json::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if matches!(part, Json::Object(_))
                    && matches!(part.get("type"), None | Some(Json::Null))
                    || field(part, "type").text() == Some("text")
                {
                    if let Some(t) = part.get("text") {
                        out.push_str(t.text().context("reasoning text must be a string")?);
                    }
                } else {
                    out.push_str(&text(part));
                }
            }
            Ok(Cow::Owned(out))
        }
        _ => Ok(text(value)),
    }
}

enum Part<'a> {
    Text(&'a str),
    Media([u32; 3], &'a Json),
}

impl<'a> Part<'a> {
    fn parse(part: &'a Json) -> Result<Self> {
        if let Some(s) = part.text() {
            return Ok(Self::Text(s));
        }
        Ok(match field(part, "type").text() {
            Some("text") => Self::Text(match part.get("text") {
                Some(t) => t.text().context("content text must be a string")?,
                None => "",
            }),
            Some("image" | "image_url") => Self::Media([VISION_START, IMAGE, VISION_END], part),
            Some("video" | "video_url") => Self::Media([VISION_START, VIDEO, VISION_END], part),
            // Wire placeholders only. No audio inference is admitted here.
            Some("audio" | "audio_url") => Self::Media([248070, 248076, 248071], part),
            _ => bail!("unsupported Qwen4 content part"),
        })
    }
}

struct Prompt<'a> {
    tok: &'a Qwen4Tokenizer,
    ids: Vec<u32>,
    layouts: &'a [Layout<'a>],
    spans: Vec<Span>,
    turns: Vec<usize>,
    written: Option<&'a Written>,
    before: written::Before,
}

pub(crate) struct Rendered {
    pub ids: Vec<u32>,
    pub spans: Vec<Span>,
    /// Where each user message starts.
    pub turns: Vec<usize>,
}

impl Prompt<'_> {
    fn data(&mut self, s: &str) -> Result<()> {
        if !s.is_empty() {
            self.ids.extend(self.tok.ordinary(s)?);
        }
        Ok(())
    }

    /// What an answer wrote since `start` gets the tokens it was written with.
    fn answered(&mut self, start: usize) {
        let Some(written) = self.written else { return };
        let from = self.before.end;
        let mut rows = self.ids[from..start].to_vec();
        for span in self.spans.iter().rev().take_while(|s| s.pads.start >= from) {
            let id = self.layouts[span.source].id;
            span.pads.clone().for_each(|row| rows[row - from] = span.mark(id, row));
        }
        let piece = &self.ids[start..];
        if let Some(ids) = written.find(self.tok, &mut self.before, &rows, piece) {
            self.ids.truncate(start);
            self.ids.extend_from_slice(&ids);
        }
    }

    fn content(&mut self, value: &Json, assistant: bool) -> Result<()> {
        let parts = match value {
            Json::Null => return Ok(()),
            Json::Array(parts) => parts,
            other => {
                let s = text(other);
                return self.data(if assistant { s.trim_matches(space) } else { &s });
            }
        };
        // Trim across empty edge parts, stopping at media. Preserve each interior BPE boundary.
        let mut parts = parts.iter().map(Part::parse).collect::<Result<Vec<_>>>()?;
        if assistant {
            for part in &mut parts {
                let Part::Text(s) = part else { break };
                *s = s.trim_start_matches(space);
                if !s.is_empty() {
                    break;
                }
            }
            for part in parts.iter_mut().rev() {
                let Part::Text(s) = part else { break };
                *s = s.trim_end_matches(space);
                if !s.is_empty() {
                    break;
                }
            }
        }
        for part in parts {
            match part {
                Part::Text(s) => self.data(s)?,
                Part::Media(ids, _) if self.layouts.is_empty() => self.ids.extend(ids),
                Part::Media(_, source) => self.expand(source)?,
            }
        }
        Ok(())
    }

    fn start(&mut self, role: &str) -> Result<()> {
        self.ids.push(IM_START);
        self.data(match role {
            "system" | "developer" => "system\n",
            "user" => "user\n",
            "assistant" => "assistant\n",
            "tool" => "tool\n",
            _ => bail!("unsupported Qwen4 message role"),
        })
    }

    fn end(&mut self) -> Result<()> {
        self.ids.push(IM_END);
        self.data("\n")
    }
}

impl Qwen4Tokenizer {
    pub fn render(&self, chat: &Chat) -> Result<Vec<u32>> {
        Ok(self.render_media(chat, &[], None)?.ids)
    }

    pub(crate) fn render_media(
        &self,
        chat: &Chat,
        layouts: &[Layout<'_>],
        written: Option<&Written>,
    ) -> Result<Rendered> {
        let effort = chat.effort()?;
        let mut prompt = Prompt {
            tok: self,
            ids: Vec::new(),
            layouts,
            spans: Vec::new(),
            turns: Vec::new(),
            written,
            before: written::Before::default(),
        };
        prompt.start("system")?;
        prompt.data(match effort {
            Effort::Off => "Reasoning effort is set to off.",
            Effort::Low => "Reasoning effort is set to low.",
            Effort::High => "Reasoning effort is set to high.",
            Effort::Xhigh => "Reasoning effort is set to xhigh.",
        })?;
        if let Some(tools) = &chat.tools {
            if !tools.is_empty() {
                prompt.data("\n\n")?;
                prompt.tools(tools)?;
            }
        }
        prompt.end()?;
        let role = |m: &Json| field(m, "role").text() == Some("user");
        let retain_from = if chat.preserve_thinking == Some(false) {
            chat.messages.iter().rposition(role).unwrap_or(0)
        } else {
            0
        };
        let mut last_calls: &[Json] = &[];
        let mut index = 0;
        while let Some(m) = chat.messages.get(index) {
            let role = field(m, "role").text().context("missing Qwen4 role")?;
            if role == "tool" {
                let n = chat.messages[index..]
                    .iter()
                    .take_while(|m| field(m, "role").text() == Some("tool"))
                    .count();
                prompt.results(&chat.messages[index..index + n], last_calls)?;
                index += n;
                continue;
            }
            if role == "user" {
                prompt.turns.push(prompt.ids.len());
            }
            prompt.start(role)?;
            if role == "assistant" {
                prompt.ids.push(THINK);
                let start = prompt.ids.len();
                if index >= retain_from {
                    let r = m
                        .get("reasoning_content")
                        .unwrap_or_else(|| field(m, "reasoning"));
                    prompt.data(reasoning(r)?.trim_matches(space))?;
                }
                prompt.answered(start);
                prompt.ids.push(END_THINK);
                let start = prompt.ids.len();
                prompt.content(field(m, "content"), true)?;
                prompt.answered(start);
                last_calls = match field(m, "tool_calls") {
                    Json::Null => &[],
                    Json::Array(calls) => calls,
                    _ => bail!("tool_calls must be an array"),
                };
                for call in last_calls {
                    prompt.call(call)?;
                }
            } else {
                prompt.content(field(m, "content"), false)?;
            }
            prompt.end()?;
            index += 1;
        }
        if chat.add_generation_prompt {
            prompt.start("assistant")?;
            prompt.ids.push(THINK);
            if effort == Effort::Off {
                prompt.ids.push(END_THINK);
            }
        }
        Ok(Rendered {
            ids: prompt.ids,
            spans: prompt.spans,
            turns: prompt.turns,
        })
    }
}
