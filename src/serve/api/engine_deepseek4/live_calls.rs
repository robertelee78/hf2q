//! Shows a DeepSeek-V4.1 tool call while the model is still writing it.
//!
//! The native parser remains the authority: when the block closes, the text
//! already sent must equal what it parses. This module only decides how much
//! of an unfinished block is certain enough to send.
use crate::core::deepseek_v41_encoding::OrderedValue;
use crate::serve::api::registry::{is_valid_tool_name, partial_marker, ParsedToolCall};

const INVOKE: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_END: &str = "</｜DSML｜ invoke>\n";
const EMPTY_INVOKE_END: &str = "\n</｜DSML｜ invoke>\n";
const PARAMETER: &str = "<｜DSML｜ parameter name=\"";
const PARAMETER_END: &str = "</｜DSML｜ parameter>";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Start,
    BetweenCalls,
    Name,
    BetweenParameters,
    Key,
    Text,
    Json,
    ParameterEnd,
    /// Not the native grammar. Send nothing more; the parser reports it.
    Malformed,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Piece {
    /// Position of the call within this block, and its function name.
    Name(usize, String),
    /// Position of the call within this block, and more of its arguments.
    Arguments(usize, String),
}

#[derive(Debug, Default)]
pub(super) struct LiveCalls {
    state: State,
    pending: String,
    keys: Vec<String>,
    sent: Vec<ParsedToolCall>,
}

enum Next {
    Took,
    NeedMore,
    Other,
}

impl LiveCalls {
    fn take(&mut self, literal: &str) -> Next {
        if self.pending.starts_with(literal) {
            self.pending.drain(..literal.len());
            Next::Took
        } else if literal.starts_with(self.pending.as_str()) {
            Next::NeedMore
        } else {
            Next::Other
        }
    }

    /// Text before `marker`, consuming both.
    fn take_until(&mut self, marker: &str) -> Option<String> {
        let at = self.pending.find(marker)?;
        let text = self.pending[..at].to_owned();
        self.pending.drain(..at + marker.len());
        Some(text)
    }

    pub(super) fn feed(&mut self, text: &str) -> Vec<Piece> {
        let mut pieces = Vec::new();
        if self.state == State::Malformed {
            return pieces;
        }
        self.pending.push_str(text);
        while self.step(&mut pieces) {}
        pieces
    }

    fn arguments(&mut self, text: &str, pieces: &mut Vec<Piece>) {
        let Some(call) = self.sent.last_mut() else {
            return;
        };
        call.arguments_json.push_str(text);
        if let Some(Piece::Arguments(_, last)) = pieces.last_mut() {
            last.push_str(text);
        } else {
            pieces.push(Piece::Arguments(self.sent.len() - 1, text.to_owned()));
        }
    }

    /// Advance by one grammar element; false when more text is needed.
    fn step(&mut self, pieces: &mut Vec<Piece>) -> bool {
        match self.state {
            State::Start => self.expect("\n", State::BetweenCalls),
            State::BetweenCalls => self.expect(INVOKE, State::Name),
            State::ParameterEnd => self.expect("\n", State::BetweenParameters),
            State::Name => {
                let Some(name) = self.take_until("\">\n") else {
                    return false;
                };
                if !is_valid_tool_name(&name) {
                    return self.malformed();
                }
                self.keys.clear();
                self.sent.push(ParsedToolCall {
                    name: name.clone(),
                    arguments_json: String::new(),
                });
                pieces.push(Piece::Name(self.sent.len() - 1, name));
                self.arguments("{", pieces);
                self.state = State::BetweenParameters;
                true
            }
            State::BetweenParameters => {
                let end = if self.keys.is_empty() {
                    EMPTY_INVOKE_END
                } else {
                    INVOKE_END
                };
                match self.take(end) {
                    Next::Took => {
                        self.arguments("}", pieces);
                        self.state = State::BetweenCalls;
                        true
                    }
                    Next::NeedMore => false,
                    Next::Other => self.expect(PARAMETER, State::Key),
                }
            }
            State::Key => {
                const FLAG: &str = "\" string=\"";
                let Some(at) = self.pending.find(FLAG) else {
                    return false;
                };
                let Some(close) = self.pending[at + FLAG.len()..].find("\">") else {
                    return false;
                };
                let key = self.pending[..at].to_owned();
                let flag = self.pending[at + FLAG.len()..][..close].to_owned();
                self.pending.drain(..at + FLAG.len() + close + 2);
                if key.contains('"') || self.keys.contains(&key) {
                    return self.malformed();
                }
                let mut text = String::new();
                if !self.keys.is_empty() {
                    text.push_str(", ");
                }
                text.push_str(&serde_json::to_string(&key).expect("JSON key"));
                text.push_str(": ");
                self.state = match flag.as_str() {
                    "true" => {
                        text.push('"');
                        State::Text
                    }
                    "false" => State::Json,
                    _ => return self.malformed(),
                };
                self.keys.push(key);
                self.arguments(&text, pieces);
                true
            }
            State::Text => {
                let done = self.take_until(PARAMETER_END);
                let closed = done.is_some();
                let value = done.unwrap_or_else(|| {
                    let ready = self.pending.len() - partial_marker(&self.pending, PARAMETER_END);
                    self.pending.drain(..ready).collect()
                });
                // JSON escapes one character at a time, so escaping the value
                // in chunks gives the same bytes as escaping it whole.
                let quoted = serde_json::to_string(&value).expect("JSON string");
                let mut text = quoted[1..quoted.len() - 1].to_owned();
                if closed {
                    text.push('"');
                    self.state = State::ParameterEnd;
                }
                if !text.is_empty() {
                    self.arguments(&text, pieces);
                }
                closed
            }
            State::Json => {
                // Numbers, booleans, lists and objects are checked first.
                let Some(value) = self.take_until(PARAMETER_END) else {
                    return false;
                };
                if serde_json::from_str::<OrderedValue>(&value).is_err() {
                    return self.malformed();
                }
                self.arguments(&value, pieces);
                self.state = State::ParameterEnd;
                true
            }
            State::Malformed => false,
        }
    }

    fn expect(&mut self, literal: &str, next: State) -> bool {
        match self.take(literal) {
            Next::Took => {
                self.state = next;
                true
            }
            Next::NeedMore => false,
            Next::Other => self.malformed(),
        }
    }

    fn malformed(&mut self) -> bool {
        self.state = State::Malformed;
        false
    }

    /// Whether everything sent is exactly what the native parser read.
    pub(super) fn matches(&self, calls: &[ParsedToolCall]) -> bool {
        self.sent.len() == calls.len()
            && self.sent.iter().zip(calls).all(|(sent, call)| {
                sent.name == call.name && sent.arguments_json == call.arguments_json
            })
    }
}
