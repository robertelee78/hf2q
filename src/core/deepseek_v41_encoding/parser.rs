//! Spaced V4.1 DSML grammar; values remain source text, not reserialized JSON.
use super::{
    split_tool_name, Message, OrderedValue, ThinkingMode, BOS, CALLS_END, CALLS_START, DSML, EOS,
    THINK_END, THINK_START,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCallFunction {
    pub name: String,
    pub arguments: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    #[serde(rename = "type")]
    pub call_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    pub function: ParsedToolCallFunction,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedAssistant {
    pub role: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}
impl ParsedAssistant {
    pub fn into_message(self) -> Message {
        let mut message = Message::new(self.role, self.content);
        message.reasoning_content = Some(self.reasoning_content);
        message.tool_calls = self
            .tool_calls
            .into_iter()
            .map(|call| super::ToolCall {
                id: None,
                namespace: call.namespace,
                function: super::ToolCallFunction {
                    name: call.function.name,
                    arguments: OrderedValue::String(call.function.arguments),
                    id: None,
                    namespace: None,
                },
            })
            .collect();
        message
    }
}
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ParseError {
    #[error("invalid DeepSeek-V4.1 completion: {0}")]
    Invalid(String),
}
fn invalid(detail: impl Into<String>) -> ParseError {
    ParseError::Invalid(detail.into())
}

pub fn parse_completion(text: &str, mode: ThinkingMode) -> Result<ParsedAssistant, ParseError> {
    let mut rest = text;
    let reasoning_content = if mode == ThinkingMode::Thinking {
        let (reasoning, tail) = split_once(rest, THINK_END, "missing </think>")?;
        // A tool block cannot precede the end of reasoning.
        if reasoning.contains(&format!("\n\n{CALLS_START}")) {
            return Err(invalid("tool calls inside reasoning"));
        }
        rest = tail;
        reasoning.to_owned()
    } else {
        String::new()
    };
    let marker = format!("\n\n{CALLS_START}");
    let (content, tool_calls) = if let Some(start) = rest.find(&marker) {
        let content = &rest[..start];
        if content.contains(EOS) {
            return Err(invalid("content after EOS"));
        }
        let after = &rest[start + marker.len()..];
        // Parse incrementally: source strings may themselves mention DSML closing markers.
        let (calls, tail) = parse_calls(after, Some(CALLS_END))?;
        if tail != EOS {
            return Err(invalid("content after tool calls or missing EOS"));
        }
        (content.to_owned(), calls)
    } else {
        let content = rest
            .strip_suffix(EOS)
            .ok_or_else(|| invalid("missing EOS"))?;
        (content.to_owned(), Vec::new())
    };
    for token in [BOS, EOS, THINK_START, THINK_END, DSML] {
        if content.contains(token) || reasoning_content.contains(token) {
            return Err(invalid(format!(
                "unexpected special token {token:?} in content"
            )));
        }
    }
    Ok(ParsedAssistant {
        role: "assistant".into(),
        content,
        reasoning_content,
        tool_calls,
    })
}

/// Parse an outer-block body after a streaming splitter has consumed the outer markers.
pub fn parse_tool_calls_body(body: &str) -> Result<Vec<ParsedToolCall>, ParseError> {
    let (calls, tail) = parse_calls(body, None)?;
    if !tail.is_empty() {
        return Err(invalid("trailing content in DSML body"));
    }
    Ok(calls)
}

fn parse_calls<'a>(
    mut body: &'a str,
    outer_end: Option<&str>,
) -> Result<(Vec<ParsedToolCall>, &'a str), ParseError> {
    const INVOKE: &str = "<｜DSML｜ invoke name=\"";
    const INVOKE_END: &str = "</｜DSML｜ invoke>";
    const PARAMETER: &str = "<｜DSML｜ parameter name=\"";
    const PARAMETER_END: &str = "</｜DSML｜ parameter>";
    let mut calls = Vec::new();
    // Official bodies begin with one newline and put exactly one between invocations.
    body = body
        .strip_prefix('\n')
        .ok_or_else(|| invalid("DSML calls must begin with newline"))?;
    loop {
        if let Some(end) = outer_end {
            if let Some(tail) = body.strip_prefix(end) {
                return Ok((calls, tail));
            }
        } else if body.is_empty() {
            return Ok((calls, body));
        }
        body = body
            .strip_prefix(INVOKE)
            .ok_or_else(|| invalid("malformed spaced DSML invoke"))?;
        let (qualified_name, tail) = split_once(body, "\">\n", "malformed DSML invoke name")?;
        if qualified_name.contains('"') {
            return Err(invalid("malformed DSML invoke name"));
        }
        let (namespace, name) =
            split_tool_name(qualified_name, None).map_err(|e| invalid(e.to_string()))?;
        body = tail;
        let mut arguments = String::from("{");
        let mut keys = Vec::new();
        while let Some(tail) = body.strip_prefix(PARAMETER) {
            let (key, tail) = split_once(tail, "\" string=\"", "malformed DSML parameter name")?;
            if key.contains('"') {
                return Err(invalid("malformed DSML parameter name"));
            }
            let (string, tail) = split_once(tail, "\">", "malformed DSML string flag")?;
            if string != "true" && string != "false" {
                return Err(invalid("DSML string flag must be true or false"));
            }
            let (value, tail) = split_once(tail, PARAMETER_END, "missing DSML parameter end")?;
            if keys.contains(&key) {
                return Err(invalid(format!("duplicate parameter {key:?}")));
            }
            if !keys.is_empty() {
                arguments.push_str(", ");
            }
            keys.push(key);
            arguments.push_str(&serde_json::to_string(key).expect("JSON key"));
            arguments.push_str(": ");
            if string == "true" {
                arguments.push_str(&serde_json::to_string(value).expect("JSON string"));
            } else {
                // Validate without destroying whitespace, nested order or source snippets.
                serde_json::from_str::<OrderedValue>(value).map_err(|e| {
                    invalid(format!("non-string parameter {key:?} is not JSON: {e}"))
                })?;
                arguments.push_str(value);
            }
            body = tail
                .strip_prefix('\n')
                .ok_or_else(|| invalid("DSML parameter must end with newline"))?;
        }
        if keys.is_empty() {
            body = body
                .strip_prefix('\n')
                .ok_or_else(|| invalid("empty DSML arguments require a blank line"))?;
        }
        body = body
            .strip_prefix(INVOKE_END)
            .ok_or_else(|| invalid("missing DSML invoke end"))?;
        arguments.push('}');
        calls.push(ParsedToolCall {
            call_type: "function".into(),
            namespace: namespace.map(str::to_owned),
            function: ParsedToolCallFunction {
                name: name.into(),
                arguments,
            },
        });
        body = body
            .strip_prefix('\n')
            .ok_or_else(|| invalid("DSML invoke must end with newline"))?;
    }
}

fn split_once<'a>(
    text: &'a str,
    marker: &str,
    error: &str,
) -> Result<(&'a str, &'a str), ParseError> {
    text.split_once(marker).ok_or_else(|| invalid(error))
}
