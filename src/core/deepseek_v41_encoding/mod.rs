//! Native DeepSeek-V4.1 conversation encoding, independent of the 0731 protocol.
//!
//! Behavioral source: official `encoding/encoding.py` at
//! `1589ebaad349c28fa53ee02584ff0b48c1728522` (Flash-1214).
//! No Python, embedded Jinja, image loading or serving policy runs here. In particular,
//! `developer` is not a native role: adapters must explicitly apply their own role rules.

mod parser;
mod preprocess;
#[cfg(test)]
mod tests;
mod tokenizer;
mod types;

pub use parser::{
    parse_completion, parse_tool_calls_body, ParseError, ParsedAssistant, ParsedToolCall,
    ParsedToolCallFunction,
};
pub use preprocess::{merge_tool_messages, parse_tagged_text};
pub use tokenizer::V41PromptTokenizer;
pub use types::{
    ConversationCase, EncodedPrompt, Message, OrderedValue, ReasoningEffort, ThinkingMode,
    ToolCall, ToolCallFunction, ToolDefinition,
};

use std::fmt::Write;

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const USER: &str = "<｜User｜>";
pub const SYSTEM: &str = "<｜System｜>";
pub const ASSISTANT: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER: &str = "<｜latest_reminder｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
pub const CALLS_START: &str = "<｜DSML｜ calls>";
pub const CALLS_END: &str = "</｜DSML｜ calls>";

// Each DSML fragment below is inserted explicitly; tool schemas are always plain.
const TOOLS_HEAD_PARTS: &[&str] = &[
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<",
    " calls>\" block like the following:\n\n<",
    " calls>\n<",
    " invoke name=\"$TOOL_NAME\">\n<",
    " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</",
    " parameter>\n...\n</",
    " invoke>\n<",
    " invoke name=\"$TOOL_NAME2\">\n...\n</",
    " invoke>\n</",
    " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ",
];
const TOOLS_FOOT: &str = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

#[derive(Debug, thiserror::Error)]
pub enum EncodingError {
    #[error("invalid DeepSeek-V4.1 input: {0}")]
    Invalid(String),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("DeepSeek-V4.1 tokenization failed: {0}")]
    Tokenization(String),
}
pub(super) fn invalid(detail: impl Into<String>) -> EncodingError {
    EncodingError::Invalid(detail.into())
}

/// Native reference controls. Mode is required; no serving/0731 defaults are inherited.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub thinking_mode: ThinkingMode,
    pub reasoning_effort: ReasoningEffort,
    pub drop_thinking: bool,
    pub add_default_bos_token: bool,
}
impl EncodeOptions {
    pub fn new(thinking_mode: ThinkingMode) -> Self {
        Self {
            thinking_mode,
            reasoning_effort: ReasoningEffort::default(),
            drop_thinking: true,
            add_default_bos_token: true,
        }
    }
}

pub fn messages_from_json(json: &str) -> Result<Vec<Message>, EncodingError> {
    Ok(serde_json::from_str(json)?)
}

/// Text-only rendering for display or comparison, not for tokenization.
pub fn encode_json(json: &str, options: EncodeOptions) -> Result<String, EncodingError> {
    Ok(encode_messages(&messages_from_json(json)?, options)?.into_text())
}

/// Preserve control boundaries for `V41PromptTokenizer::encode`. To collect
/// image records as well, use `encode_messages_with_context`.
pub fn encode_messages(
    messages: &[Message],
    options: EncodeOptions,
) -> Result<EncodedPrompt, EncodingError> {
    encode_impl(messages, &[], options, false)
}

/// Context contributes protocol state but neither prompt bytes nor returned image records.
pub fn encode_messages_with_context(
    messages: &[Message],
    context: &[Message],
    options: EncodeOptions,
) -> Result<EncodedPrompt, EncodingError> {
    encode_impl(messages, context, options, true)
}

fn encode_impl(
    messages: &[Message],
    context: &[Message],
    options: EncodeOptions,
    collect_images: bool,
) -> Result<EncodedPrompt, EncodingError> {
    for message in context.iter().chain(messages) {
        preprocess::validate_text(message)?;
        if !matches!(
            message.role.as_str(),
            "system" | "user" | "assistant" | "tool" | "latest_reminder"
        ) {
            return Err(invalid(format!(
                "unsupported native role {:?}",
                message.role
            )));
        }
    }
    let mut full = merge_tool_messages(context);
    let context_len = full.len();
    full.extend(merge_tool_messages(messages));
    preprocess::sort_tool_results(&mut full);
    let (context, current) = full.split_at_mut(context_len);
    preprocess::process_images(context, false)?;
    let images = preprocess::process_images(current, collect_images)?;
    let drop_thinking = options.drop_thinking && !full.iter().any(|m| !m.tools.is_empty());
    let last_user = find_last_user_index(&full);
    if options.thinking_mode == ThinkingMode::Thinking && drop_thinking {
        for message in full.iter_mut().take(last_user.map_or(0, |i| i)) {
            if message.role == "assistant" {
                message.reasoning_content = None;
            }
        }
    }
    let mut prompt = EncodedPrompt::default();
    if context_len == 0 && options.add_default_bos_token {
        prompt.push_special(BOS);
    }
    for index in context_len..full.len() {
        render_into(
            &mut prompt,
            index,
            &full,
            &options,
            drop_thinking,
            last_user,
        )?;
    }
    prompt.images = images;
    Ok(prompt)
}

/// Last real user turn; tool-result-only turns do not discard current reasoning.
pub fn find_last_user_index(messages: &[Message]) -> Option<usize> {
    messages
        .iter()
        .enumerate()
        .rev()
        .find(|(i, m)| {
            (m.role == "user" || (m.role == "system" && *i > 0))
                && !m.content_blocks.as_ref().is_some_and(|blocks| {
                    !blocks.is_empty()
                        && !blocks
                            .iter()
                            .any(|b| matches!(b.field("type"), "text" | "image" | "image_url"))
                })
        })
        .map(|(i, _)| i)
}

/// Render one already-preprocessed message, matching the reference `render_message` API.
pub fn render_message(
    index: usize,
    messages: &[Message],
    options: EncodeOptions,
) -> Result<String, EncodingError> {
    if index >= messages.len() {
        return Err(invalid("message index out of range"));
    }
    let mut out = EncodedPrompt::default();
    render_into(
        &mut out,
        index,
        messages,
        &options,
        options.drop_thinking,
        find_last_user_index(messages),
    )?;
    Ok(out.into_text())
}

fn render_into(
    out: &mut EncodedPrompt,
    index: usize,
    messages: &[Message],
    options: &EncodeOptions,
    drop_thinking: bool,
    last_user: Option<usize>,
) -> Result<(), EncodingError> {
    let message = &messages[index];
    let thinking = options.thinking_mode == ThinkingMode::Thinking;
    if index == 0 && (thinking || message.role == "system") {
        out.push_special(SYSTEM);
    }
    if index == 0 && thinking {
        let _ = write!(out, "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", options.reasoning_effort.budget());
    }
    match message.role.as_str() {
        "system" => {
            if index > 0 {
                out.push_special(SYSTEM);
            }
            render_content(out, message, false);
            if !message.tools.is_empty() {
                out.push_str("\n\n");
                render_tools(out, &message.tools)?;
            }
            if let Some(format) = message.response_format.as_ref().filter(|v| v.truthy()) {
                out.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                out.push_str(&format.python_json());
            }
        }
        "user" => {
            out.push_special(USER);
            if let Some(blocks) = message.content_blocks.as_ref().filter(|b| !b.is_empty()) {
                for (i, block) in blocks.iter().enumerate() {
                    if i > 0 {
                        out.push_str("\n\n");
                    }
                    match block.field("type") {
                        "text" => out.push_str(block.field("text")),
                        "image" | "image_url" => out.push_special(IMAGE_PLACEHOLDER),
                        "tool_result" => {
                            out.push_str("<tool_result>");
                            if let Some(OrderedValue::Array(parts)) = block.get("content") {
                                for (i, part) in parts.iter().enumerate() {
                                    if i > 0 {
                                        out.push_str("\n\n");
                                    }
                                    if part.field("type") == "text" {
                                        out.push_str(part.field("text"));
                                    } else if matches!(part.field("type"), "image" | "image_url") {
                                        out.push_special(IMAGE_PLACEHOLDER);
                                    } else {
                                        let _ = write!(out, "[Unsupported {}]", part.field("type"));
                                    }
                                }
                            } else {
                                out.push_str(block.field("content"));
                            }
                            out.push_str("</tool_result>");
                        }
                        kind => {
                            let _ = write!(out, "[Unsupported {kind}]");
                        }
                    }
                }
            } else {
                render_content(out, message, false);
            }
        }
        "latest_reminder" => {
            out.push_special(LATEST_REMINDER);
            render_content(out, message, false);
        }
        "assistant" => {
            let task_output = index > 0 && messages[index - 1].task.is_some();
            if thinking && !task_output && (!drop_thinking || last_user.is_none_or(|i| index > i)) {
                render_assistant_text(out, message.reasoning_content.as_deref().unwrap_or(""));
                out.push_special(THINK_END);
            }
            render_content(out, message, true);
            render_tool_calls(out, &message.tool_calls)?;
            if !message.wo_eos {
                out.push_special(EOS);
            }
        }
        role => {
            return Err(invalid(format!(
                "unsupported native role {role:?}; preprocess tool messages"
            )))
        }
    }
    if messages
        .get(index + 1)
        .is_some_and(|m| m.role != "assistant" && m.role != "latest_reminder")
    {
        return Ok(());
    }
    if let Some(task) = &message.task {
        let token = match task.as_str() {
            "action" => "<｜action｜>",
            "query" => "<｜query｜>",
            "authority" => "<｜authority｜>",
            "domain" => "<｜domain｜>",
            "title" => "<｜title｜>",
            "read_url" => "<｜read_url｜>",
            _ => return Err(invalid(format!("invalid task {task:?}"))),
        };
        if task == "action" {
            out.push_special(ASSISTANT);
            out.push_special(if thinking { THINK_START } else { THINK_END });
        }
        out.push_special(token);
    } else if message.role == "user" || (message.role == "system" && index > 0) {
        out.push_special(ASSISTANT);
        out.push_special(
            if thinking && (!drop_thinking || last_user.is_none_or(|i| index >= i)) {
                THINK_START
            } else {
                THINK_END
            },
        );
    }
    Ok(())
}

fn render_content(out: &mut EncodedPrompt, message: &Message, assistant: bool) {
    if let Some(text) = message.content.as_ref().and_then(OrderedValue::text) {
        if assistant {
            render_assistant_text(out, text);
        } else {
            out.push_str(text);
        }
    } else if let Some(blocks) = &message.content_blocks {
        let mut first = true;
        for block in blocks {
            match block.field("type") {
                "text" | "image" | "image_url" => {
                    if !first {
                        out.push_str("\n\n");
                    }
                    first = false;
                    if block.field("type") == "text" {
                        if assistant {
                            render_assistant_text(out, block.field("text"));
                        } else {
                            out.push_str(block.field("text"));
                        }
                    } else {
                        out.push_special(IMAGE_PLACEHOLDER);
                    }
                }
                _ => {}
            }
        }
    }
}

// Flash-1214 applies this whitelist to assistant content, reasoning and DSML
// argument keys/values, never to invoke names, schemas or a completed prompt.
fn render_assistant_text(out: &mut EncodedPrompt, text: &str) {
    const GROUNDING: &[&str] = &[
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    ];
    let mut cursor = 0;
    for (at, _) in text.match_indices('<') {
        if let Some(token) = GROUNDING
            .iter()
            .find(|token| text[at..].starts_with(**token))
        {
            out.push_str(&text[cursor..at]);
            out.push_special(token);
            cursor = at + token.len();
        }
    }
    out.push_str(&text[cursor..]);
}

pub(super) fn split_tool_name<'a>(
    name: &'a str,
    namespace: Option<&'a str>,
) -> Result<(Option<&'a str>, &'a str), EncodingError> {
    let (namespace, name) = if let Some((prefix, bare)) = name.split_once("::") {
        if namespace.is_some_and(|n| n != prefix) {
            return Err(invalid("conflicting tool namespaces"));
        }
        (Some(prefix), bare)
    } else {
        (namespace, name)
    };
    if name.contains("::") {
        return Err(invalid("tool name must not contain '::'"));
    }
    if namespace.is_some_and(|n| n.contains("::")) {
        return Err(invalid("tool namespace must not contain '::'"));
    }
    Ok((namespace, name))
}

/// Normalize function schemas, retaining every field's insertion order.
pub fn tools_from_openai_format(
    tools: &[ToolDefinition],
) -> Result<Vec<OrderedValue>, EncodingError> {
    tools
        .iter()
        .map(|tool| {
            let mut function = tool.function.clone();
            if !matches!(function, OrderedValue::Object(_)) {
                return Err(invalid("tool function must be an object"));
            }
            let namespace = tool
                .namespace
                .as_ref()
                .filter(|n| !matches!(n, OrderedValue::Null))
                .or_else(|| function.get("namespace"));
            let ns_name = namespace.map(|n| n.text().unwrap_or_else(|| n.field("name")));
            let name = function
                .get("name")
                .and_then(OrderedValue::text)
                .ok_or_else(|| invalid("tool function requires a name"))?;
            let (ns, bare) = split_tool_name(name, ns_name)?;
            let name = ns.map_or_else(|| bare.to_owned(), |ns| format!("{ns}::{bare}"));
            let description = namespace
                .filter(|n| matches!(n, OrderedValue::Object(_)))
                .map(|n| n.field("description"))
                .filter(|d| !d.is_empty())
                .map(|d| format!("{d}\n{}", function.field("description")));
            function.set("name", OrderedValue::String(name));
            function.remove("namespace");
            if let Some(description) = description {
                function.set("description", OrderedValue::String(description));
            }
            Ok(function)
        })
        .collect()
}

fn render_tools(out: &mut EncodedPrompt, tools: &[ToolDefinition]) -> Result<(), EncodingError> {
    for (index, part) in TOOLS_HEAD_PARTS.iter().enumerate() {
        if index > 0 {
            out.push_special(DSML);
        }
        out.push_str(part);
    }
    out.push_special(THINK_START);
    out.push_str("), you MUST output your complete reasoning inside ");
    out.push_special(THINK_START);
    out.push_str("...");
    out.push_special(THINK_END);
    out.push_str(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    out.push_special(THINK_END);
    out.push_str(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (index, schema) in tools_from_openai_format(tools)?.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&schema.python_json());
    }
    out.push_str(TOOLS_FOOT);
    Ok(())
}

fn render_tool_calls(out: &mut EncodedPrompt, calls: &[ToolCall]) -> Result<(), EncodingError> {
    if calls.is_empty() {
        return Ok(());
    }
    out.push_str("\n\n");
    out.push('<');
    out.push_special(DSML);
    out.push_str(" calls>");
    out.push('\n');
    for (i, call) in calls.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let namespace = call
            .namespace
            .as_deref()
            .filter(|n| !n.is_empty())
            .or(call.function.namespace.as_deref());
        let (namespace, name) = split_tool_name(&call.function.name, namespace)?;
        out.push('<');
        out.push_special(DSML);
        out.push_str(" invoke name=\"");
        if let Some(namespace) = namespace {
            out.push_str(namespace);
            out.push_str("::");
        }
        out.push_str(name);
        out.push_str("\">\n");
        let original = &call.function.arguments;
        let first = original
            .text()
            .and_then(|text| serde_json::from_str::<OrderedValue>(text).ok());
        let second = first
            .as_ref()
            .and_then(OrderedValue::text)
            .and_then(|text| serde_json::from_str::<OrderedValue>(text).ok());
        let value = second.as_ref().or(first.as_ref()).unwrap_or(original);
        if let OrderedValue::Object(arguments) = value {
            for (i, (key, value)) in arguments.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                render_parameter(out, key, value);
            }
        } else {
            render_parameter(out, "arguments", original);
        }
        out.push_str("\n</");
        out.push_special(DSML);
        out.push_str(" invoke>");
    }
    out.push('\n');
    out.push_str("</");
    out.push_special(DSML);
    out.push_str(" calls>");
    Ok(())
}

fn render_parameter(out: &mut EncodedPrompt, key: &str, value: &OrderedValue) {
    out.push('<');
    out.push_special(DSML);
    out.push_str(" parameter name=\"");
    render_assistant_text(out, key);
    if let Some(text) = value.text() {
        out.push_str("\" string=\"true\">");
        render_assistant_text(out, text);
    } else {
        out.push_str("\" string=\"false\">");
        render_assistant_text(out, &value.python_json());
    }
    out.push_str("</");
    out.push_special(DSML);
    out.push_str(" parameter>");
}

/// Load the reference's single-case, case-array or bare message-array JSON forms.
pub fn cases_from_json(json: &str) -> Result<Vec<ConversationCase>, EncodingError> {
    let value: OrderedValue = serde_json::from_str(json)?;
    let values = match value {
        OrderedValue::Array(messages)
            if messages.first().is_some_and(|m| m.get("role").is_some()) =>
        {
            vec![OrderedValue::Object(vec![(
                "messages".into(),
                OrderedValue::Array(messages),
            )])]
        }
        OrderedValue::Array(cases) => cases,
        case => vec![case],
    };
    values
        .into_iter()
        .map(|v| Ok(serde_json::from_str(&v.python_json())?))
        .collect()
}

pub fn encode_case(
    case: &ConversationCase,
    fallback_mode: ThinkingMode,
) -> Result<EncodedPrompt, EncodingError> {
    let mut options = EncodeOptions::new(case.thinking_mode.clone().unwrap_or(fallback_mode));
    options.reasoning_effort = ReasoningEffort::try_from(&case.reasoning_effort)?;
    if let Some(tools) = &case.tools {
        let mut messages = case.messages.clone();
        let first = messages
            .first_mut()
            .ok_or_else(|| invalid("a case with tools must contain at least one message"))?;
        first.tools.clone_from(tools);
        encode_messages_with_context(&messages, &case.context, options)
    } else {
        encode_messages_with_context(&case.messages, &case.context, options)
    }
}
