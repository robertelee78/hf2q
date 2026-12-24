use super::{field, space, text, Json, Prompt, CALL, END_CALL};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;

fn association(id: &Json) -> std::borrow::Cow<'_, str> {
    match id {
        Json::Bool(b) => std::borrow::Cow::Borrowed(if *b { "True" } else { "False" }),
        _ => text(id),
    }
}

const HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const USAGE: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

pub(super) fn function(call: &Json) -> &Json {
    match call.get("function") {
        Some(f @ Json::Object(_)) => f,
        _ => call,
    }
}

fn arguments(body: &mut String, args: &Json) -> Result<()> {
    let parsed;
    let args = match args {
        Json::Null => return Ok(()),
        Json::String(raw) => {
            let raw = raw.trim_matches(space);
            if raw.is_empty() {
                return Ok(());
            }
            parsed = serde_json::from_str(raw).context("invalid tool arguments JSON")?;
            &parsed
        }
        other => other,
    };
    let objects = match args {
        Json::Array(items) => items.as_slice(),
        _ => std::slice::from_ref(args),
    };
    for object in objects {
        let Json::Object(fields) = object else {
            bail!("expected tool argument object")
        };
        for (key, value) in fields {
            body.push_str("<parameter=");
            body.push_str(key);
            body.push_str(">\n");
            body.push_str(&text(value));
            body.push_str("\n</parameter>\n");
        }
    }
    Ok(())
}

impl Prompt<'_> {
    fn call_body(&mut self, body: &str) -> Result<()> {
        self.ids.push(CALL);
        self.data("\n")?;
        // Never split at '=' or around parameter data: e.g. '=bash' merges across '='.
        self.data(body)
    }

    pub(super) fn tools(&mut self, tools: &[Json]) -> Result<()> {
        self.data(HEAD)?;
        for tool in tools {
            ensure!(matches!(tool, Json::Object(_)), "expected function schema");
            if field(tool, "type").text() == Some("function") && tool.get("function").is_some() {
                self.data(&tool.python_json())?;
            } else {
                let schema = tool.get("function").unwrap_or(tool).python_json();
                self.data(&format!(r#"{{"type": "function", "function": {schema}}}"#))?;
            }
            self.data("\n")?;
        }
        self.data(USAGE)?;
        self.call_body(EXAMPLE)?;
        self.ids.push(END_CALL);
        Ok(())
    }

    pub(super) fn call(&mut self, call: &Json) -> Result<()> {
        let f = function(call);
        let name = match f.get("name") {
            None => "",
            Some(v) => v.text().context("tool function name must be text")?,
        };
        let mut body = format!("<function={name}>\n");
        arguments(&mut body, field(f, "arguments"))?;
        body.push_str("</function>\n");
        let start = self.ids.len() + 1;
        self.call_body(&body)?;
        self.answered(start);
        self.ids.push(END_CALL);
        Ok(())
    }

    pub(super) fn results(&mut self, run: &[Json], calls: &[Json]) -> Result<()> {
        let mut positions = HashMap::new();
        for (position, call) in calls.iter().enumerate() {
            let id = field(call, "id");
            if !matches!(id, Json::Null) {
                positions.entry(association(id)).or_insert(position);
            }
        }
        // Sort a fully resolved run stably. A single unknown ID preserves the entire input order.
        let sorted: Option<Vec<_>> = run
            .iter()
            .map(|m| {
                let id = m.get("tool_call_id").or_else(|| m.get("id"))?;
                if matches!(id, Json::Null) {
                    return None;
                }
                Some((*positions.get(&association(id))?, m))
            })
            .collect();
        let emit = |m: &Json| -> Result<()> {
            self.start("tool")?;
            self.content(field(m, "content"), false)?;
            self.data("\n")?;
            self.end()
        };
        if let Some(mut ordered) = sorted {
            ordered.sort_by_key(|&(position, _)| position);
            ordered.into_iter().map(|(_, m)| m).try_for_each(emit)
        } else {
            run.iter().try_for_each(emit)
        }
    }
}
