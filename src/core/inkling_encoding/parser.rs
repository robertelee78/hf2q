use super::{json, InklingTokenizer, ASSISTANT, CALL, END, EOS, ORDINARY, TEXT, THINK, TOOL_TEXT};
use anyhow::{bail, ensure, Context, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Text,
    Thinking,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    Content(Channel, String),
    InvokeTool {
        name: String,
        arguments: String,
        id: String,
    },
    /// Not a JSON invocation. It must not be dispatched as one.
    InvokeText {
        name: String,
        text: String,
        id: String,
    },
    EndSampling,
}
#[derive(Debug)]
pub enum Event<'a> {
    Delta(Channel, &'a str),
    Complete { message: Output, tokens: usize },
}

#[derive(Clone, Copy)]
enum Phase {
    Start,
    Header,
    Body(u32),
    Done,
    Failed,
}

/// Consume actual generated IDs (including the stop). A malformed call never emits
/// a partial invocation, even when its payload arrives over many batches.
pub struct Parser<'a> {
    tok: &'a InklingTokenizer,
    phase: Phase,
    author: Vec<u8>,
    bytes: Vec<u8>,
    sent: usize,
    tokens: usize,
    next_call: usize,
}
impl<'a> Parser<'a> {
    pub fn new(tok: &'a InklingTokenizer, prior_calls: usize) -> Self {
        Self {
            tok,
            phase: Phase::Start,
            author: Vec::new(),
            bytes: Vec::new(),
            sent: 0,
            tokens: 0,
            next_call: prior_calls,
        }
    }
    /// The CALL author is known, but its arguments are not yet validated.
    /// Only a subsequent complete invocation is callable.
    pub fn tool_header(&self) -> Result<(String, String)> {
        ensure!(
            matches!(self.phase, Phase::Body(CALL)),
            "incomplete Inkling tool header"
        );
        let name = std::str::from_utf8(&self.author)?;
        Ok((call_id(name, self.next_call), name.to_owned()))
    }

    pub fn feed(&mut self, ids: &[u32], mut emit: impl FnMut(Event<'_>)) -> Result<()> {
        for &id in ids {
            if let Err(e) = self.token(id, &mut emit) {
                self.phase = Phase::Failed;
                return Err(e);
            }
        }
        Ok(())
    }
    pub fn finish(self) -> Result<()> {
        ensure!(
            matches!(self.phase, Phase::Start | Phase::Done),
            "unterminated or invalid Inkling output"
        );
        Ok(())
    }
    fn token(&mut self, id: u32, emit: &mut impl FnMut(Event<'_>)) -> Result<()> {
        self.tokens += 1;
        match self.phase {
            Phase::Start if id == ASSISTANT => self.phase = Phase::Header,
            Phase::Start if id == EOS => {
                self.phase = Phase::Done;
                self.complete(Output::EndSampling, emit);
            }
            Phase::Header if id < ORDINARY => self.author.extend(self.tok.decode_bytes(&[id])?),
            Phase::Header if matches!(id, TEXT | THINK | CALL | TOOL_TEXT) => {
                std::str::from_utf8(&self.author)?;
                ensure!(
                    !matches!(id, CALL | TOOL_TEXT) || !self.author.is_empty(),
                    "missing Inkling tool author"
                );
                self.phase = Phase::Body(id);
            }
            Phase::Body(kind) if id < ORDINARY => {
                self.bytes.extend(self.tok.decode_bytes(&[id])?);
                if let Some(channel) = channel(kind) {
                    let pending = &self.bytes[self.sent..];
                    let chunk = match std::str::from_utf8(pending) {
                        Ok(s) => s,
                        Err(e) if e.error_len().is_none() => {
                            std::str::from_utf8(&pending[..e.valid_up_to()])?
                        }
                        Err(e) => return Err(e.into()),
                    };
                    if !chunk.is_empty() {
                        emit(Event::Delta(channel, chunk));
                        self.sent += chunk.len();
                    }
                }
            }
            Phase::Body(kind) if id == END => {
                let body = String::from_utf8(std::mem::take(&mut self.bytes))?;
                let name = String::from_utf8(std::mem::take(&mut self.author))?;
                let message = if let Some(c) = channel(kind) {
                    Output::Content(c, body)
                } else {
                    let i = self.next_call;
                    self.next_call = i.checked_add(1).context("Inkling tool counter overflow")?;
                    if kind == TOOL_TEXT {
                        Output::InvokeText {
                            name,
                            text: body,
                            id: call_id("unknown", i),
                        }
                    } else {
                        let json::Fields(fields) = serde_json::from_str(&body)?;
                        ensure!(fields.len() == 2, "expected name and args in Inkling call");
                        let declared: String = serde_json::from_str(
                            fields.get("name").context("missing name")?.get(),
                        )?;
                        ensure!(name == declared, "Inkling call author mismatch");
                        let args = fields.get("args").context("missing args")?;
                        json::object(args, false)?;
                        Output::InvokeTool {
                            id: call_id(&name, i),
                            name,
                            arguments: args.get().to_owned(),
                        }
                    }
                };
                self.sent = 0;
                self.phase = Phase::Start;
                self.complete(message, emit);
            }
            _ => bail!("unexpected Inkling output token {id}"),
        }
        Ok(())
    }
    fn complete(&mut self, message: Output, emit: &mut impl FnMut(Event<'_>)) {
        emit(Event::Complete {
            message,
            tokens: std::mem::take(&mut self.tokens),
        });
    }
}
fn call_id(name: &str, index: usize) -> String {
    format!("functions.{name}:{index}")
}

fn channel(kind: u32) -> Option<Channel> {
    match kind {
        TEXT => Some(Channel::Text),
        THINK => Some(Channel::Thinking),
        _ => None,
    }
}
