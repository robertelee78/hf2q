//! Marks the control tokens written out in a chat request before a template
//! renders it. See [`crate::core::written_tokens`].

use super::engine::ChatEncoding;
use super::schema::{ChatMessage, ContentPart, MessageContent, Tool};
use crate::core::written_tokens::{count, Marker};
use crate::serve::deepseek_encoding::DeepseekEncoding;
use serde_json::Value;
use tokenizers::Tokenizer;

/// `None` for Flash-1214: its own encoder keeps text and control tokens apart.
pub(super) fn marker<'a>(
    encoding: ChatEncoding<'_>,
    tokenizer: &'a Tokenizer,
) -> anyhow::Result<Option<Marker<'a>>> {
    match encoding {
        ChatEncoding::Native(DeepseekEncoding::V41Flash1017) => Ok(None),
        _ => Marker::new(tokenizer).map(Some),
    }
}

pub(super) fn mark_request(
    marker: &Marker<'_>,
    encoding: ChatEncoding<'_>,
    messages: &mut [ChatMessage],
    tools: Option<&mut Vec<Tool>>,
) {
    let template = match encoding {
        ChatEncoding::Jinja(template) => template,
        ChatEncoding::Native(_) => "",
    };
    // Some templates look for their own tokens in an earlier answer: Qwen takes
    // the thinking out at `</think>`, Gemma at `<channel|>`. Those stay.
    let looked_for = |token: &str| {
        ['\'', '"'].iter().any(|q| {
            template.contains(&format!("{q}{token}{q} in ")) || template.contains(&format!("split({q}{token}{q})"))
        })
    };
    let none = |_: &str| false;
    for message in messages {
        let mut begins = message.role == "assistant";
        let mut mark = |text: &mut String| {
            if std::mem::take(&mut begins) {
                // Only in the thinking that the answer begins with: elsewhere the
                // template would leave out text before a token that it mentions.
                let mut answer = text.split_off(thinking_end(text));
                marker.mark(text, &looked_for);
                marker.mark(&mut answer, &none);
                text.push_str(&answer);
            } else {
                marker.mark(text, &none);
            }
            // The next part or message may go on in the middle of a token.
            marker.close(text, false);
        };
        match &mut message.content {
            Some(MessageContent::Text(text)) => mark(text),
            Some(MessageContent::Parts(parts)) => {
                for part in parts {
                    if let ContentPart::Text { text } = part {
                        mark(text);
                    }
                }
            }
            None => {}
        }
        // Gemma prints the role as it is; Flash-0731 refuses one it does not know.
        if !template.is_empty() {
            marker.mark(&mut message.role, &none);
        }
        let calls = message.tool_calls.iter_mut().flatten().map(|call| &mut call.id);
        for text in message.reasoning_content.iter_mut().chain(&mut message.name).chain(&mut message.tool_call_id).chain(calls) {
            marker.mark(text, &none);
        }
        for call in message.tool_calls.iter_mut().flatten() {
            marker.mark(&mut call.function.name, &none);
            let arguments = &mut call.function.arguments;
            // JSON can hide a token behind escapes (`<|\"|>`), so mark the values.
            match serde_json::from_str::<Value>(arguments) {
                Ok(mut value @ Value::Object(_)) => {
                    mark_json(marker, &mut value);
                    let marked = value.to_string();
                    // Flash-0731 prints both of two equal keys; `value` has the last.
                    if count(marked.as_bytes()) > 0 || marker.found(arguments) > 0 {
                        *arguments = marked;
                    }
                }
                _ => marker.mark(arguments, &none),
            }
        }
    }
    for tool in tools.into_iter().flatten() {
        marker.mark(&mut tool.function.name, &none);
        if let Some(text) = &mut tool.function.description {
            marker.mark(text, &none);
        }
        if let Some(parameters) = &mut tool.function.parameters {
            mark_json(marker, parameters);
        }
    }
}

/// Where the thinking ends that an earlier answer begins with.
fn thinking_end(text: &str) -> usize {
    let blocks = [("<think>", "</think>"), ("<|channel>", "<channel|>")];
    let block = blocks.iter().find(|(open, _)| text.trim_start().starts_with(open));
    block.and_then(|(_, close)| Some(text.find(close)? + close.len())).unwrap_or(0)
}

fn mark_json(marker: &Marker<'_>, value: &mut Value) {
    match value {
        Value::String(text) => marker.mark(text, &|_| false),
        Value::Array(items) => items.iter_mut().for_each(|item| mark_json(marker, item)),
        Value::Object(fields) => {
            *fields = std::mem::take(fields)
                .into_iter()
                .map(|(mut name, mut value)| {
                    marker.mark(&mut name, &|_| false);
                    mark_json(marker, &mut value);
                    (name, value)
                })
                .collect();
        }
        _ => {}
    }
}

/// Says so when the template printed fewer marks than it was given: it left a
/// text out, or changed it so that the token cannot be put back.
pub(super) fn check_rendered(messages: &[ChatMessage], tools: Option<&[Tool]>, rendered: &str) {
    let of = |text: &str| count(text.as_bytes());
    let mut given = 0;
    for message in messages {
        given += match &message.content {
            Some(MessageContent::Text(text)) => of(text),
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text { text } => of(text),
                    _ => 0,
                })
                .sum(),
            None => 0,
        };
        given += message.reasoning_content.as_deref().map_or(0, of);
        for call in message.tool_calls.iter().flatten() {
            given += of(&call.function.name) + of(&call.function.arguments);
        }
    }
    for Tool { function, .. } in tools.into_iter().flatten() {
        given += of(&function.name) + function.description.as_deref().map_or(0, of);
        given += function.parameters.as_ref().map_or(0, |parameters| of(&parameters.to_string()));
    }
    let printed = of(rendered);
    if printed < given {
        tracing::warn!(given, printed, "the chat template left out text with written control tokens, or changed it");
    }
}
