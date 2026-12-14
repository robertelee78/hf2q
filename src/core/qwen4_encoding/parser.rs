use super::{
    field, tools::function, Json, Qwen4Tokenizer, BASE, CALL, END_CALL, END_THINK, EOS, THINK,
};
use anyhow::{ensure, Context, Result};
use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value};
use std::sync::LazyLock;

#[derive(Debug, Serialize)]
pub struct Assistant {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Serialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

fn parse_call(body: &str, tools: &[Json]) -> Result<ToolCall> {
    static FUNCTION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)\A\r?\n<function=([^>\r\n]+)>\r?\n(.*?)</function>\r?\n\z").unwrap()
    });
    static PARAMETER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)\A<parameter=([^>\r\n]+)>\r?\n(.*?)\r?\n</parameter>\r?\n").unwrap()
    });
    let capture = FUNCTION
        .captures(body)
        .context("invalid Qwen4 function markup")?;
    let name = &capture[1];
    let schema = tools
        .iter()
        .map(function)
        .find(|f| field(f, "name").text() == Some(name));
    let properties = schema
        .and_then(|f| f.get("parameters"))
        .and_then(|p| p.get("properties"));
    let mut remaining = &capture[2];
    let mut arguments = Map::new();
    while !remaining.is_empty() {
        let pair = PARAMETER
            .captures(remaining)
            .context("invalid Qwen4 parameter markup")?;
        let (key, raw) = (&pair[1], &pair[2]);
        // The reference parser guesses JSON even for code and identifiers. A declared
        // string parameter takes precedence; schema-free parsing retains reference behavior.
        let ty = properties
            .and_then(|p| p.get(key))
            .and_then(|p| p.get("type"));
        let string = match ty {
            Some(Json::Array(types)) => types.iter().any(|t| t.text() == Some("string")),
            Some(t) => t.text() == Some("string"),
            None => false,
        };
        let value = if string {
            Value::String(raw.to_owned())
        } else {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
        };
        arguments.insert(key.to_owned(), value);
        remaining = &remaining[pair[0].len()..];
    }
    Ok(ToolCall {
        name: name.to_owned(),
        arguments,
    })
}

impl Qwen4Tokenizer {
    /// Original assistant body IDs including any prefilled think controls, without ChatML header.
    pub fn parse_assistant(&self, ids: &[u32], tools: &[Json]) -> Result<Assistant> {
        let mut ids = ids.split(|id| EOS.contains(id)).next().unwrap_or_default();
        let decode =
            |part: &[u32]| -> Result<String> { Ok(String::from_utf8(self.decode_bytes(part)?)?) };
        let reasoning_content = if ids.first() == Some(&THINK) {
            let end = ids
                .iter()
                .position(|&id| id == END_THINK)
                .context("missing </think> ID")?;
            let reasoning = decode(&ids[1..end])?;
            ids = &ids[end + 1..];
            Some(reasoning)
        } else {
            None
        };
        let first = ids.iter().position(|&id| id == CALL).unwrap_or(ids.len());
        let content = if first == 0 {
            None
        } else {
            Some(decode(&ids[..first])?)
        };
        let mut tool_calls = Vec::new();
        ids = &ids[first..];
        while !ids.is_empty() {
            let end = ids
                .iter()
                .position(|&id| id == END_CALL)
                .context("missing </tool_call> ID")?;
            let body = &ids[1..end];
            ensure!(
                body.iter().all(|&id| id < BASE),
                "unexpected control ID in tool body"
            );
            tool_calls.push(parse_call(&decode(body)?, tools)?);
            ids = &ids[end + 1..];
            ids = &ids[ids.iter().position(|&id| id == CALL).unwrap_or(ids.len())..];
        }
        Ok(Assistant {
            reasoning_content,
            content,
            tool_calls,
        })
    }
}
