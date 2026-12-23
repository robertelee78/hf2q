//! Keep the original numeric lexemes local to this protocol. Global serde_json
//! arbitrary_precision would change every existing family's deserialization.
use crate::core::deepseek_v41_encoding::OrderedValue;
use anyhow::{ensure, Context, Result};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::value::RawValue;
use std::io::{self, Write};

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum Json {
    Null,
    Bool(bool),
    Number(Box<RawValue>),
    String(String),
    Array(Vec<Json>),
    Object(IndexMap<String, Json>),
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(d)?;
        Self::parse(&raw, 0).map_err(serde::de::Error::custom)
    }
}

impl Json {
    // RawValue validates the JSON before dispatch. Parse children by reference so
    // nested numbers never pass through serde_json::Value's f64 fallback.
    fn parse(raw: &RawValue, depth: usize) -> Result<Self> {
        ensure!(depth < 128, "Qwen4 JSON nesting limit");
        let s = raw.get();
        Ok(match s.as_bytes()[0] {
            b'n' => Self::Null,
            b't' | b'f' => Self::Bool(s == "true"),
            b'"' => Self::String(serde_json::from_str(s)?),
            b'[' => Self::Array(
                serde_json::from_str::<Vec<&RawValue>>(s)?
                    .into_iter()
                    .map(|v| Self::parse(v, depth + 1))
                    .collect::<Result<_>>()?,
            ),
            b'{' => Self::Object(
                serde_json::from_str::<IndexMap<String, &RawValue>>(s)?
                    .into_iter()
                    .map(|(k, v)| Ok((k, Self::parse(v, depth + 1)?)))
                    .collect::<Result<_>>()?,
            ),
            _ => {
                let value = if s.contains(['.', 'e', 'E']) {
                    let n =
                        serde_json::Number::from_f64(s.parse()?).context("non-finite argument")?;
                    OrderedValue::Number(n).python_json()
                } else if s == "-0" {
                    "0".to_owned()
                } else {
                    s.to_owned()
                };
                Self::Number(RawValue::from_string(value)?)
            }
        })
    }

    pub fn text(&self) -> Option<&str> {
        if let Self::String(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn get(&self, key: &str) -> Option<&Self> {
        if let Self::Object(fields) = self {
            fields.get(key)
        } else {
            None
        }
    }

    pub(super) fn python_json(&self) -> String {
        let mut bytes = Vec::new();
        self.serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, Spacing,
        ))
        .expect("JSON buffer");
        String::from_utf8(bytes).expect("UTF-8 JSON")
    }
}

struct Spacing;
impl serde_json::ser::Formatter for Spacing {
    fn begin_array_value<W: Write + ?Sized>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            out.write_all(b", ")
        }
    }
    fn begin_object_key<W: Write + ?Sized>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(out, first)
    }
    fn begin_object_value<W: Write + ?Sized>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}
