use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt::{self, Write};

/// JSON retaining object insertion order, including nested tool arguments and schemas.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum OrderedValue {
    #[default]
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<OrderedValue>),
    Object(Vec<(String, OrderedValue)>),
}

impl<'de> Deserialize<'de> for OrderedValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OrderedValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedValue::Null)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedValue::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OrderedValue::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(OrderedValue::Number(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(OrderedValue::Number(v.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                serde_json::Number::from_f64(v)
                    .map(OrderedValue::Number)
                    .ok_or_else(|| E::custom("non-finite number"))
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OrderedValue::String(v.into()))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(OrderedValue::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(v) = a.next_element()? {
                    out.push(v);
                }
                Ok(OrderedValue::Array(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut out: Vec<(String, OrderedValue)> = Vec::new();
                while let Some((k, v)) = a.next_entry()? {
                    // Python dicts retain the first position but the last value of a duplicate key.
                    if let Some((_, old)) = out.iter_mut().find(|(key, _)| key == &k) {
                        *old = v;
                    } else {
                        out.push((k, v));
                    }
                }
                Ok(OrderedValue::Object(out))
            }
        }
        d.deserialize_any(V)
    }
}

impl Serialize for OrderedValue {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => s.serialize_none(),
            Self::Bool(v) => s.serialize_bool(*v),
            Self::Number(v) => v.serialize(s),
            Self::String(v) => s.serialize_str(v),
            Self::Array(v) => {
                let mut seq = s.serialize_seq(Some(v.len()))?;
                for item in v {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Object(v) => {
                let mut map = s.serialize_map(Some(v.len()))?;
                for (key, value) in v {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

impl OrderedValue {
    pub fn text(&self) -> Option<&str> {
        if let Self::String(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn get(&self, key: &str) -> Option<&Self> {
        if let Self::Object(v) = self {
            v.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    pub(super) fn set(&mut self, key: &str, value: Self) {
        if let Self::Object(v) = self {
            if let Some((_, old)) = v.iter_mut().find(|(k, _)| k == key) {
                *old = value;
            } else {
                v.push((key.into(), value));
            }
        }
    }
    pub(super) fn remove(&mut self, key: &str) -> Option<Self> {
        if let Self::Object(v) = self {
            v.iter().position(|(k, _)| k == key).map(|i| v.remove(i).1)
        } else {
            None
        }
    }
    pub(super) fn field(&self, key: &str) -> &str {
        self.get(key).and_then(Self::text).unwrap_or("")
    }
    pub(super) fn truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(v) => *v,
            Self::Number(v) => v.as_f64() != Some(0.0),
            Self::String(v) => !v.is_empty(),
            Self::Array(v) => !v.is_empty(),
            Self::Object(v) => !v.is_empty(),
        }
    }
    /// Python `json.dumps(..., ensure_ascii=False)` spacing and insertion order.
    pub fn python_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }
    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
            Self::Number(v) if v.is_f64() => {
                let number = format!("{:?}", v.as_f64().expect("float number"));
                if let Some((mantissa, exponent)) = number.split_once('e') {
                    let exponent: i32 = exponent.parse().expect("float exponent");
                    let _ = write!(
                        out,
                        "{mantissa}e{}{exponent:02}",
                        if exponent < 0 { "-" } else { "+" },
                        exponent = exponent.unsigned_abs()
                    );
                } else {
                    out.push_str(&number);
                }
            }
            Self::Number(v) => {
                let _ = write!(out, "{v}");
            }
            Self::String(v) => out.push_str(&serde_json::to_string(v).expect("JSON string")),
            Self::Array(v) => {
                out.push('[');
                for (i, value) in v.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    value.write_json(out);
                }
                out.push(']');
            }
            Self::Object(v) => {
                out.push('{');
                for (i, (key, value)) in v.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(key).expect("JSON key"));
                    out.push_str(": ");
                    value.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub function: OrderedValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<OrderedValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: OrderedValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<OrderedValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_blocks: Option<Vec<OrderedValue>>,
    #[serde(default, deserialize_with = "null_vec")]
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<OrderedValue>,
    #[serde(default, deserialize_with = "null_vec")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default)]
    pub wo_eos: bool,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(OrderedValue::String(content.into())),
            content_blocks: None,
            tools: Vec::new(),
            response_format: None,
            tool_calls: Vec::new(),
            reasoning_content: None,
            tool_call_id: None,
            task: None,
            wo_eos: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

/// A validated native numeric control. Adapter-specific aliases belong to the adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningEffort(u8);
impl ReasoningEffort {
    pub fn new(budget: u8) -> Result<Self, super::EncodingError> {
        if (1..=100).contains(&budget) {
            Ok(Self(budget))
        } else {
            Err(super::invalid(
                "reasoning effort must be int within [1,100]",
            ))
        }
    }
    pub fn budget(self) -> u8 {
        self.0
    }
}
impl Default for ReasoningEffort {
    fn default() -> Self {
        Self(75)
    }
}
impl TryFrom<&OrderedValue> for ReasoningEffort {
    type Error = super::EncodingError;
    fn try_from(value: &OrderedValue) -> Result<Self, Self::Error> {
        let budget = match value {
            OrderedValue::Null => 75,
            OrderedValue::String(v) => match v.as_str() {
                "low" => 50,
                "high" => 75,
                "max" => 100,
                _ => 0,
            },
            OrderedValue::Number(v) => v.as_u64().and_then(|v| u8::try_from(v).ok()).unwrap_or(0),
            _ => 0,
        };
        Self::new(budget)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationCase {
    pub messages: Vec<Message>,
    #[serde(default, deserialize_with = "null_vec")]
    pub context: Vec<Message>,
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub thinking_mode: Option<ThinkingMode>,
    #[serde(default)]
    pub reasoning_effort: OrderedValue,
}

/// Native V4.1 rendering. Text and trusted spans cannot be mutated independently.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EncodedPrompt {
    pub(super) prompt: String,
    pub(super) special_ranges: Vec<std::ops::Range<usize>>,
    /// Current-message images only, in rendered prompt order. Context images are excluded.
    pub images: Vec<OrderedValue>,
}

impl EncodedPrompt {
    pub fn as_str(&self) -> &str {
        &self.prompt
    }

    /// Ascending, disjoint UTF-8 byte ranges recorded when protocol tokens are inserted.
    /// Adjacent controls retain separate ranges. Source text is plain except for
    /// grounding markers in assistant text, reasoning and tool arguments.
    pub fn special_ranges(&self) -> &[std::ops::Range<usize>] {
        &self.special_ranges
    }

    /// Discard span information for text-only consumers; do not re-tokenize this string.
    pub fn into_text(self) -> String {
        self.prompt
    }

    pub(super) fn push_special(&mut self, token: &str) {
        let start = self.prompt.len();
        self.prompt.push_str(token);
        self.special_ranges.push(start..self.prompt.len());
    }

    pub(super) fn push_str(&mut self, text: &str) {
        self.prompt.push_str(text);
    }

    pub(super) fn push(&mut self, ch: char) {
        self.prompt.push(ch);
    }
}

impl fmt::Write for EncodedPrompt {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.push_str(text);
        Ok(())
    }
}

pub(super) fn text_block(text: String) -> OrderedValue {
    OrderedValue::Object(vec![
        ("type".into(), OrderedValue::String("text".into())),
        ("text".into(), OrderedValue::String(text)),
    ])
}

fn null_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}
