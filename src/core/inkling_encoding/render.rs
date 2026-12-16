use super::{
    json, InklingTokenizer, ASSISTANT, CALL, END, EOS, IMAGE, PATCH, SYSTEM, TEXT, THINK, TOOL,
    USER, XML,
};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

#[derive(Deserialize)]
pub struct Chat {
    pub messages: Vec<Message>,
    tools: Option<Vec<Tool>>,
    reasoning_effort: Option<Box<RawValue>>,
}

impl Chat {
    pub(crate) fn text_only(&self) -> bool {
        self.messages.iter().all(|m| {
            m.audio.is_none()
                && !matches!(&m.content, Some(Content::Parts(parts)) if parts.iter().any(|part|
                    matches!(part, Part::Typed {kind, ..} if !matches!(kind.as_str(), "text" | "input_text"))))
        })
    }

    /// Unlike a bridge fragment, a completion must have every prior result.
    /// The renderer still checks each ID, name, role and argument object.
    pub(crate) fn prepare_completion(&mut self, level: f64, declare: bool) -> Result<()> {
        ensure!(!self.messages.is_empty(), "empty Inkling conversation");
        let mut pending = 0usize;
        for message in &self.messages {
            if matches!(message.role, Role::Tool) {
                pending = pending.checked_sub(1).context("unexpected tool result")?;
            } else {
                ensure!(pending == 0, "missing Inkling tool result");
                pending = message.tool_calls.as_ref().map_or(0, Vec::len);
            }
        }
        ensure!(pending == 0, "missing Inkling tool result");
        if !declare {
            self.tools = None;
        }
        self.reasoning_effort = Some(serde_json::value::to_raw_value(&level)?);
        Ok(())
    }
}

#[derive(Deserialize)]
struct Tool {
    #[serde(rename = "type")]
    kind: String,
    function: Definition,
}
#[derive(Deserialize)]
struct Definition {
    name: String,
    description: Option<String>,
    parameters: Option<Box<RawValue>>,
}
#[derive(Deserialize)]
struct Call {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: Invocation,
}
#[derive(Deserialize)]
struct Invocation {
    name: String,
    arguments: Box<RawValue>,
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}
#[derive(Deserialize)]
pub struct Message {
    role: Role,
    name: Option<String>,
    tool_call_id: Option<String>,
    reasoning_content: Option<String>,
    content: Option<Content>,
    tool_calls: Option<Vec<Call>>,
    audio: Option<serde::de::IgnoredAny>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Part {
    String(String),
    Typed {
        #[serde(rename = "type")]
        kind: String,
        text: Option<String>,
    },
}

/// Supplied in encounter order by the decoded-image owner, not by the request body.
#[derive(Clone, Copy)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}
impl ImageSize {
    pub fn patches(self) -> Result<usize> {
        ensure!(self.width > 0 && self.height > 0, "empty Inkling image");
        (self.width.div_ceil(40) as usize)
            .checked_mul(self.height.div_ceil(40) as usize)
            .context("Inkling image overflow")
    }
}

#[derive(Default)]
struct Calls {
    used: HashSet<String>,
    pending: HashMap<String, String>,
}

/// Each bridge returns only the suffix. Offsets in `images` are relative to this segment.
pub struct Prompt {
    pub ids: Vec<u32>,
    pub images: Vec<Range<usize>>,
    calls: Calls,
}
impl Prompt {
    pub fn call_count(&self) -> usize {
        self.calls.used.len()
    }

    /// External histories needn't number their IDs sequentially. Don't issue
    /// an ID already used by a client, even when a name recurs on this turn.
    pub(crate) fn next_call_index(&self) -> Result<usize> {
        let mut next = self.call_count();
        for id in &self.calls.used {
            if let Some(i) = id
                .strip_prefix("functions.")
                .and_then(|s| s.rsplit_once(':'))
                .and_then(|(_, suffix)| suffix.parse::<usize>().ok())
            {
                next = next.max(i.checked_add(1).context("tool index overflow")?);
            }
        }
        Ok(next)
    }

    /// Consuming the previous state prevents replaying a tool result on this branch.
    pub fn bridge(
        self,
        tok: &InklingTokenizer,
        messages: &[Message],
        images: &[ImageSize],
    ) -> Result<Self> {
        let mut next = Self {
            ids: Vec::new(),
            images: Vec::new(),
            calls: self.calls,
        };
        next.append(tok, messages, images, None)?;
        Ok(next)
    }
    fn span(
        &mut self,
        tok: &InklingTokenizer,
        role: u32,
        name: Option<&str>,
        kind: u32,
        data: &str,
    ) -> Result<()> {
        self.ids.push(role);
        if let Some(author) = name {
            self.ids.extend(tok.ordinary(author)?);
        }
        self.ids.push(kind);
        self.ids.extend(tok.ordinary(data)?);
        self.ids.push(END);
        Ok(())
    }
    fn append(
        &mut self,
        tok: &InklingTokenizer,
        messages: &[Message],
        images: &[ImageSize],
        mut effort: Option<String>,
    ) -> Result<()> {
        let mut sizes = images.iter();
        for m in messages {
            let role = match m.role {
                Role::User => USER,
                Role::Assistant => ASSISTANT,
                Role::System => SYSTEM,
                Role::Tool => TOOL,
            };
            if role != SYSTEM {
                if let Some(level) = effort.take() {
                    self.span(tok, SYSTEM, None, TEXT, &level)?;
                }
            }
            let resolved;
            let name = match role {
                TOOL => {
                    let id = m.tool_call_id.as_ref().context("missing tool_call_id")?;
                    resolved = self
                        .calls
                        .pending
                        .remove(id)
                        .context("unbound Inkling tool result")?;
                    ensure!(
                        m.name.as_ref().is_none_or(|v| v == &resolved),
                        "tool result name mismatch"
                    );
                    Some(resolved.as_str())
                }
                ASSISTANT => m.name.as_deref(),
                _ => None,
            };
            ensure!(
                role == TOOL || m.tool_call_id.is_none(),
                "unexpected tool_call_id"
            );
            let calls = m.tool_calls.as_deref().unwrap_or_default();
            let thinking = m.reasoning_content.as_deref().unwrap_or_default();
            ensure!(
                role == ASSISTANT || (calls.is_empty() && thinking.is_empty()),
                "only assistant may think or call tools"
            );
            if !thinking.is_empty() {
                self.span(tok, role, name, THINK, thinking)?;
            }
            let has_body = !calls.is_empty() || !thinking.is_empty();
            match &m.content {
                Some(Content::Text(t)) => {
                    if !t.is_empty() || !has_body {
                        self.span(tok, role, name, TEXT, t)?;
                    }
                }
                Some(Content::Parts(parts)) => {
                    ensure!(!parts.is_empty() || has_body, "empty Inkling content parts");
                    for part in parts {
                        match part {
                            Part::String(t) => self.span(tok, role, name, TEXT, t)?,
                            Part::Typed { kind, text } => match kind.as_str() {
                                "text" | "input_text" => self.span(
                                    tok,
                                    role,
                                    name,
                                    TEXT,
                                    text.as_deref().context("missing text")?,
                                )?,
                                "image" | "image_url" | "input_image"
                                    if role == USER || role == TOOL =>
                                {
                                    let length =
                                        sizes.next().context("missing decoded image")?.patches()?;
                                    self.ids.push(role);
                                    if let Some(n) = name {
                                        self.ids.extend(tok.ordinary(n)?);
                                    }
                                    self.ids.push(IMAGE);
                                    let start = self.ids.len();
                                    let end = start
                                        .checked_add(length)
                                        .filter(|&n| n < 1_048_576)
                                        .context("image exceeds Inkling context")?;
                                    self.ids.resize(end, PATCH);
                                    self.images.push(start..end);
                                    self.ids.push(END);
                                }
                                _ => bail!("unsupported Inkling content {kind} for this role"),
                            },
                        }
                    }
                }
                None => ensure!(has_body, "missing Inkling content"),
            }
            for call in calls {
                let f = &call.function;
                ensure!(
                    call.kind == "function"
                        && !call.id.is_empty()
                        && !f.name.is_empty()
                        && name.is_none_or(|n| n == f.name)
                        && self.calls.used.insert(call.id.clone()),
                    "invalid Inkling tool identity"
                );
                let args = arguments(&f.arguments)?;
                let body = format!(
                    "{{\"name\":{},\"args\":{args}}}",
                    serde_json::to_string(&f.name)?
                );
                self.span(tok, ASSISTANT, Some(&f.name), CALL, &body)?;
                self.calls.pending.insert(call.id.clone(), f.name.clone());
            }
            if role == ASSISTANT {
                self.ids.push(EOS);
            }
        }
        ensure!(sizes.next().is_none(), "unbound decoded image");
        if let Some(level) = effort {
            self.span(tok, SYSTEM, None, TEXT, &level)?;
        }
        Ok(())
    }
}

fn arguments(raw: &RawValue) -> Result<String> {
    if raw.get().starts_with('"') {
        let text: String = serde_json::from_str(raw.get())?;
        json::object(serde_json::from_str(&text)?, false)
    } else {
        json::object(raw, false)
    }
}

pub(crate) fn parse_effort(input: Option<&RawValue>) -> Result<f64> {
    let value = match input.map(RawValue::get) {
        None => 0.9,
        Some(s) if s.starts_with('"') => match serde_json::from_str::<String>(s)?.trim() {
            "none" => 0.,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            _ => bail!("unknown Inkling reasoning_effort"),
        },
        Some(s) => s
            .parse::<f64>()
            .context("invalid Inkling reasoning_effort")?,
    };
    ensure!(
        (0.0..=0.99).contains(&value),
        "reasoning_effort must be in [0,0.99]"
    );
    Ok(value)
}

fn effort(input: Option<&RawValue>) -> Result<String> {
    let value = parse_effort(input)?;
    let spelling = if value == 0. {
        "0".to_owned()
    } else {
        json::real(value)?
    };
    Ok(format!("Thinking effort level: {spelling}"))
}

impl InklingTokenizer {
    pub fn render(&self, chat: &Chat, images: &[ImageSize]) -> Result<Prompt> {
        let mut prompt = Prompt {
            ids: Vec::new(),
            images: Vec::new(),
            calls: Calls::default(),
        };
        if let Some(tools) = chat.tools.as_ref().filter(|v| !v.is_empty()) {
            let mut seen = HashSet::new();
            let mut specs = String::from("[");
            for (i, tool) in tools.iter().enumerate() {
                let f = &tool.function;
                ensure!(
                    tool.kind == "function" && !f.name.is_empty() && seen.insert(&f.name),
                    "invalid Inkling tool declaration"
                );
                if i > 0 {
                    specs.push(',');
                }
                let parameters = match &f.parameters {
                    Some(x) => json::object(x, true)?,
                    None => "{}".into(),
                };
                let description =
                    serde_json::to_string(f.description.as_deref().unwrap_or_default())?;
                let name = serde_json::to_string(&f.name)?;
                use std::fmt::Write;
                write!(specs,"{{\"description\":{description},\"name\":{name},\"parameters\":{parameters},\"type\":\"function\"}}")?;
            }
            specs.push(']');
            prompt.span(self, SYSTEM, Some("tool_declare"), XML, &specs)?;
        }
        prompt.append(
            self,
            &chat.messages,
            images,
            Some(effort(chat.reasoning_effort.as_deref())?),
        )?;
        Ok(prompt)
    }
}
