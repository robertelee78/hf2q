use super::{
    field, tools::function, Json, Qwen4Tokenizer, CALL, END_CALL, END_THINK, EOS, IM_END, THINK,
};
use anyhow::{Context, Result};
use indexmap::IndexMap;
use regex::Regex;
use serde::Serialize;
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
    pub arguments: IndexMap<String, Json>,
}

fn parse_call(body: &str, tools: &[Json]) -> Result<ToolCall> {
    static FUNCTION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z").unwrap()
    });
    static PARAMETER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>").unwrap()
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
    let mut arguments = IndexMap::new();
    for pair in PARAMETER.captures_iter(&capture[2]) {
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
            Json::String(raw.to_owned())
        } else {
            serde_json::from_str(raw).unwrap_or_else(|_| Json::String(raw.to_owned()))
        };
        arguments.insert(key.to_owned(), value);
    }
    Ok(ToolCall {
        name: name.to_owned(),
        arguments,
    })
}

impl Qwen4Tokenizer {
    /// Apply the generation stop policy before parsing an assistant body.
    pub fn parse_generated(&self, ids: &[u32], tools: &[Json]) -> Result<Assistant> {
        let end = ids
            .iter()
            .position(|id| EOS.contains(id))
            .unwrap_or(ids.len());
        self.parse_assistant(&ids[..end], tools)
    }

    /// Original assistant body IDs including any prefilled think controls, without ChatML header.
    pub fn parse_assistant(&self, ids: &[u32], tools: &[Json]) -> Result<Assistant> {
        let mut ids = ids.split(|&id| id == IM_END).next().unwrap_or_default();
        let decode = |part: &[u32]| -> Result<String> {
            Ok(String::from_utf8(self.decode_bytes(part)?)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
        };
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
