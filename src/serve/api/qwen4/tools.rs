//! Only ordinary bytes occur inside CALL / END_CALL. Neither delimiter is a
//! textual GBNF literal: sampling owns both IDs and restarts this grammar per
//! call, allowing different functions on the same turn.
use crate::core::qwen4_encoding::Json;
use crate::serve::api::{
    grammar::{
        self,
        json_schema::{self, accepts_instance, format_literal},
        regex_gbnf::{regex_to_gbnf_body, Surface},
        repetition::exact_repetition,
        GrammarRuntime,
    },
    schema::{Tool, ToolCallFunction, ToolChoiceValue},
};
use anyhow::{bail, ensure, Context, Result};
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::fmt::Write;

pub(super) struct Tools {
    pub required: bool,
    pub parallel: bool,
    pub initial: GrammarRuntime,
    declarations: Vec<(String, Value)>,
}

impl Tools {
    pub fn compile(tools: &[Tool], choice: &ToolChoiceValue, parallel: bool) -> Result<Self> {
        let mut rules = Rules::default();
        let mut declarations = Vec::new();
        let mut alternatives = Vec::new();
        for tool in tools {
            let name = &tool.function.name;
            if matches!(choice, ToolChoiceValue::Function(wanted) if wanted != name) {
                continue;
            }
            let empty = json!({"type":"object", "properties":{}});
            let schema = tool.function.parameters.as_ref().unwrap_or(&empty);
            for variant in json_schema::normalize_schema_variants(schema)? {
                let id = declarations.len();
                rules.function(name, &variant, id)?;
                alternatives.push(format!("call-{id}"));
                declarations.push((name.clone(), variant));
            }
        }
        ensure!(!alternatives.is_empty(), "no eligible Qwen4 function");
        let source = format!("root ::= {}\n{}", alternatives.join(" | "), rules.source);
        let grammar = grammar::parse(&source)?;
        let root = grammar.rule_id("root").context("missing Qwen4 tool rule")?;
        let initial = GrammarRuntime::new(grammar, root).context("invalid function grammar")?;
        Ok(Self {
            initial,
            parallel,
            declarations,
            required: matches!(
                choice,
                ToolChoiceValue::Required | ToolChoiceValue::Function(_)
            ),
        })
    }

    /// E1's reference recovery (skip junk, overwrite duplicate keys, infer
    /// unquoted JSON) isn't safe for dispatch. Consume the *entire* native
    /// record and remove exactly one framing LF on either side of each value.
    pub fn parse(&self, body: &[u8]) -> Result<ToolCallFunction> {
        let (name, params) = std::str::from_utf8(body)?
            .strip_prefix("\n<function=")
            .and_then(|s| s.strip_suffix("</function>\n"))
            .and_then(|s| s.split_once(">\n"))
            .context("invalid function record")?;
        for (candidate, schema) in &self.declarations {
            if name != candidate {
                continue;
            }
            let Some(arguments) = parse_params(params, schema)? else {
                continue;
            };
            if accepts_instance(&serde_json::from_str(&arguments)?, schema)? {
                return Ok(ToolCallFunction {
                    name: name.into(),
                    arguments,
                });
            }
        }
        bail!("generated call does not match a declared function")
    }
}

fn parse_params(mut params: &str, schema: &Value) -> Result<Option<String>> {
    let mut args = IndexMap::new();
    while !params.is_empty() {
        let (key, rest) = params
            .strip_prefix("<parameter=")
            .and_then(|s| s.split_once(">\n"))
            .context("invalid parameter header")?;
        let (raw, rest) = rest
            .split_once("\n</parameter>\n")
            .context("incomplete parameter")?;
        params = rest;
        let Some(property) = schema["properties"].get(key) else {
            return Ok(None);
        };
        // A declared string (including a string enum or union) wins even
        // when its bytes happen to be a number, null, object or quoted JSON.
        let value = if property["type"] == "string" {
            Json::String(raw.into())
        } else if declares_string(property) {
            let text = Value::String(raw.into());
            if accepts_instance(&text, property)? {
                let Value::String(s) = text else {
                    unreachable!()
                };
                Json::String(s)
            } else {
                let Ok(parsed) = serde_json::from_str(raw) else {
                    return Ok(None);
                };
                parsed
            }
        } else if let Ok(json) = serde_json::from_str(raw) {
            json
        } else {
            Json::String(raw.into())
        };
        ensure!(args.insert(key, value).is_none(), "duplicate parameter");
    }
    Ok(Some(serde_json::to_string(&args)?))
}

fn declares_string(schema: &Value) -> bool {
    schema["type"] == "string"
        || schema["enum"]
            .as_array()
            .is_some_and(|v| v.iter().any(Value::is_string))
        || ["oneOf", "anyOf"].iter().any(|key| {
            schema[*key]
                .as_array()
                .is_some_and(|v| v.iter().any(declares_string))
        })
}

#[derive(Default)]
struct Rules {
    source: String,
    values: usize,
    raw: bool,
}

impl Rules {
    fn add(&mut self, name: &str, body: &str) -> Result<()> {
        ensure!(
            self.source.len().saturating_add(body.len()) < 4 * 1024 * 1024,
            "Qwen4 tool grammar exceeds 4 MiB"
        );
        writeln!(self.source, "{name} ::= {body}")?;
        Ok(())
    }

    fn function(&mut self, name: &str, schema: &Value, id: usize) -> Result<()> {
        ensure!(
            schema.as_bool() != Some(false) && schema.get("type").is_none_or(|v| v == "object"),
            "function parameters must be an object schema"
        );
        ensure!(
            !["enum", "anyOf", "oneOf", "propertyNames"]
                .iter()
                .any(|k| schema.get(*k).is_some()),
            "unsupported Qwen4 parameter-object constraint"
        );
        let props = schema["properties"].as_object();
        let required = schema["required"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let count = props.map_or(0, |p| p.len());
        let min = schema["minProperties"].as_u64().unwrap_or(0) as usize;
        let max = schema["maxProperties"].as_u64().unwrap_or(u64::MAX) as usize;
        ensure!(
            min <= count && max >= required.len() && min <= max,
            "unsatisfiable parameter count"
        );
        for key in required {
            ensure!(
                props.is_some_and(|p| p.contains_key(key.as_str().unwrap_or_default())),
                "undeclared required parameter"
            );
        }
        let mut mandatory = Vec::new();
        for (i, (key, value)) in props.into_iter().flatten().enumerate() {
            ensure!(
                !key.is_empty() && !key.contains(['\0', '<', '>', '\n', '\r']),
                "unsafe Qwen4 parameter name"
            );
            let rule = self.value(value)?;
            let header = format_literal(&format!("<parameter={key}>\n"));
            self.add(
                &format!("p-{id}-{i}"),
                &format!(r#"{header} ( {rule} ) "\n</parameter>\n""#),
            )?;
            mandatory.push(required.iter().any(|v| v == key));
        }
        // A subset state permits every ordering without allowing duplicate
        // keys or an early close. Bound the exponential expansion; larger
        // definitions use declaration order with optional fields exactly once.
        let sequence = if count <= 10 {
            for seen in 0usize..(1 << count) {
                let n = seen.count_ones() as usize;
                if n > max {
                    continue;
                }
                let mut options = Vec::new();
                let mut missing = 0;
                for (i, &needed) in mandatory.iter().enumerate() {
                    if seen & (1 << i) == 0 && needed {
                        missing += 1;
                    }
                }
                if missing == 0 && n >= min {
                    options.push("\"\"".to_string());
                }
                for (i, &needed) in mandatory.iter().enumerate() {
                    let next = seen | (1 << i);
                    if next != seen && n + missing + usize::from(!needed) <= max {
                        options.push(format!("p-{id}-{i} args-{id}-{next}"));
                    }
                }
                if !options.is_empty() {
                    self.add(&format!("args-{id}-{seen}"), &options.join(" | "))?;
                }
            }
            format!("args-{id}-0")
        } else {
            ensure!(
                min <= required.len() && max >= count,
                "bounded parameter count requires at most ten keys"
            );
            mandatory
                .iter()
                .enumerate()
                .map(|(i, &needed)| format!("p-{id}-{i}{}", if needed { "" } else { "?" }))
                .collect::<Vec<_>>()
                .join(" ")
        };
        self.add(
            &format!("call-{id}"),
            &format!(r#""\n<function={name}>\n" {sequence} "</function>\n""#),
        )
    }

    fn value(&mut self, schema: &Value) -> Result<String> {
        if let Some(branches) = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(Value::as_array)
        {
            let alts = branches
                .iter()
                .map(|b| self.value(b))
                .collect::<Result<Vec<_>>>()?;
            return Ok(format!("( {} )", alts.join(" | ")));
        }
        if let Some(values) = schema["enum"].as_array() {
            let mut alts = Vec::new();
            for v in values {
                let raw = v
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string());
                ensure!(
                    !raw.contains('\0') && !raw.contains("\n</parameter>"),
                    "ambiguous Qwen4 enum value"
                );
                alts.push(format_literal(&raw));
            }
            ensure!(!alts.is_empty(), "empty parameter enum");
            return Ok(alts.join(" | "));
        }
        if schema["type"] == "string"
            || (schema.as_bool() != Some(false) && schema.get("type").is_none())
        {
            let min = schema["minLength"].as_u64().unwrap_or_default();
            let max = schema["maxLength"].as_u64();
            let pattern = schema["pattern"].as_str();
            let format = schema["format"].as_str();
            ensure!(
                usize::from(pattern.is_some())
                    + usize::from(format.is_some())
                    + usize::from(min != 0 || max.is_some())
                    <= 1,
                "cannot combine string constraints on Qwen4 raw parameters"
            );
            if let Some(pattern) = pattern {
                return regex_to_gbnf_body(pattern, Surface::RawOutput)
                    .map_err(|e| anyhow::anyhow!("{e}"));
            }
            if let Some(format) = format {
                return Ok(json_schema::string_format_gbnf(format, Surface::RawOutput)?);
            }
            if min != 0 || max.is_some() {
                ensure!(
                    max.is_none_or(|v| v >= min),
                    "invalid parameter string bounds"
                );
                let rep = exact_repetition(r"[^\x00]", min, max);
                let mut body = format!("root ::= {}\n", rep.expr);
                for (name, value) in rep.rules {
                    writeln!(body, "{name} ::= {value}")?;
                }
                return self.embed(&body);
            }
            if !self.raw {
                // Reserve only a line starting with the closing delimiter.
                // '<', backslashes, CRs, indentation and blank lines are data.
                let close = "</parameter>";
                let mut options = Vec::new();
                for (i, ch) in close.char_indices() {
                    let prefix = format_literal(&close[..i]);
                    options.push(format!(r#"{prefix} [^\x00\n{ch}] [^\x00\n]*"#));
                    options.push(prefix);
                }
                self.add("raw-line", &options.join(" | "))?;
                self.add("raw", r#"[^\x00\n]* ( "\n" raw-line )*"#)?;
                self.raw = true;
            }
            return Ok("raw".into());
        }
        self.embed(&json_schema::schema_to_gbnf(schema)?)
    }

    fn embed(&mut self, source: &str) -> Result<String> {
        let id = self.values;
        self.values += 1;
        let parsed = grammar::parse(source)?;
        let renamed = grammar::rename_rules(&parsed, |name| format!("value-{id}-{name}"));
        let body = grammar::serialize(&renamed);
        ensure!(
            self.source.len() + body.len() <= 4 * 1024 * 1024,
            "Qwen4 tool grammar exceeds 4 MiB"
        );
        self.source.push_str(&body);
        Ok(format!("value-{id}-root"))
    }
}
