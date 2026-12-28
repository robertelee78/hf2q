mod media;

pub(crate) use media::{Picture, Pixels};

use super::{constraints::Constraints, Vocabulary};
use crate::core::inkling_encoding::{parse_effort, Chat, Fields, TOKENS};
use crate::serve::{
    api::{
        reasoning_controls::{EffortLevel, ThinkingLevels},
        schema::{ApiError, ChatCompletionRequest, OverflowPolicy},
    },
    sampler_pure::SamplingParams,
};
use anyhow::ensure;
use serde::Deserialize;
use serde_json::{json, value::RawValue, Value};

pub(super) fn invalid(param: &str, reason: impl ToString) -> ApiError {
    ApiError::invalid_value(param, reason.to_string())
}

pub(super) fn unsupported(param: &str) -> ApiError {
    ApiError::unsupported_input(param, "not supported by Inkling")
}

/// Operator --default-* values, never values left over from a previous family.
/// H generation_config.json sets T=1, not a nucleus, min-p or rank cutoff.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Defaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub thinking_token_budget: Option<u32>,
    pub tool_thinking_token_budget: Option<u32>,
}

impl Defaults {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.temperature.is_none_or(|v| (0.0..=2.0).contains(&v)),
            "invalid default temperature"
        );
        ensure!(
            self.top_p.is_none_or(|v| (0.0..=1.0).contains(&v)),
            "invalid default top_p"
        );
        ensure!(
            self.min_p.is_none_or(|v| (0.0..=1.0).contains(&v)),
            "invalid default min_p"
        );
        ensure!(
            self.repetition_penalty
                .is_none_or(|v| v.is_finite() && v > 0.0),
            "invalid default repetition penalty"
        );
        Ok(())
    }

    pub fn describe(&self) -> Value {
        let field = |configured: Option<f64>, builtin: Option<f64>| json!({"value":configured.or(builtin),"origin":if configured.is_some() {"operator"} else {"built-in"}});
        json!({
            "temperature":field(self.temperature.map(f64::from),Some(1.)),
            "top_p":field(self.top_p.map(f64::from),Some(1.)),
            "top_k":field(self.top_k.map(f64::from),Some(0.)),
            "min_p":field(self.min_p.map(f64::from),Some(0.)),
            "repetition_penalty":field(self.repetition_penalty.map(f64::from),Some(1.)),
            "thinking_token_budget":field(self.thinking_token_budget.map(f64::from),None),
            "tool_thinking_token_budget":field(self.tool_thinking_token_budget.map(f64::from),None),
            "reasoning_effort":field(None,Some(0.9)),
            "reasoning_policy":"[0,.99]; none=0, minimal=.1. At or below .1, or with thinking disabled, the model still writes a short thought of at most 512 tokens. Unless the request sets thinking_token_budget, it is also at most half of max_tokens, and there is none when max_tokens is below 256. thinking_token_budget=0 allows none; one empty native thinking frame can still consume completion tokens.",
        })
    }
}

fn merge<T: PartialEq>(slot: &mut Option<T>, value: T, param: &str) -> Result<(), ApiError> {
    if slot.as_ref().is_some_and(|old| old != &value) {
        return Err(invalid(param, "contradictory request aliases"));
    }
    *slot = Some(value);
    Ok(())
}

/// `none` is the lowest effort: the model still writes a short thought.
pub(super) fn thinking_levels() -> ThinkingLevels {
    ThinkingLevels::new(|name| match name {
        Some(name) => RawValue::from_string(format!("\"{name}\""))
            .ok()
            .and_then(|raw| parse_effort(Some(&raw)).ok()),
        None => Some(Controls::default().level()),
    })
}

/// With thinking off, a request for fewer tokens gets them all as its answer.
const SMALL_ANSWER: usize = 256;

#[derive(Default)]
struct Controls {
    effort: Option<f64>,
    enabled: Option<bool>,
    budget: Option<usize>,
}

impl Controls {
    fn set(&mut self, key: &str, raw: &RawValue) -> Result<(), ApiError> {
        match key {
            "effort" | "reasoning_effort" => {
                let value = parse_effort(Some(raw)).map_err(|e| invalid("reasoning_effort", e))?;
                merge(&mut self.effort, value, "reasoning_effort")
            }
            "enabled" | "thinking" | "enable_thinking" | "hf2q_enable_thinking" => {
                let value = serde_json::from_str(raw.get()).map_err(|e| invalid(key, e))?;
                merge(&mut self.enabled, value, key)
            }
            "max_tokens" | "thinking_token_budget" => {
                let value = serde_json::from_str(raw.get()).map_err(|e| invalid(key, e))?;
                merge(&mut self.budget, value, "thinking_token_budget")
            }
            _ => Err(unsupported(key)),
        }
    }

    fn level(&self) -> f64 {
        self.effort
            .unwrap_or(if self.enabled == Some(false) { 0. } else { 0.9 })
    }

    fn resolve(
        &self,
        defaults: &Defaults,
        required: bool,
        max: usize,
    ) -> Result<(f64, usize), ApiError> {
        let effort = self.level();
        let visible = effort > 0.1;
        if self.enabled.is_some_and(|enabled| enabled != visible) {
            return Err(invalid(
                "reasoning_effort",
                "effort contradicts the visible thinking setting",
            ));
        }
        // Without its short thought the model often ignores a clear tool
        // request. It must not use up a small answer, and 0 is a hard off.
        let small = !visible && max < SMALL_ANSWER && self.budget.is_none();
        if self.budget == Some(0) || small {
            return Ok((effort, 0));
        }
        let ceiling = match effort {
            e if e <= 0.2 => EffortLevel::Low,
            e if e <= 0.7 => EffortLevel::Medium,
            e if e <= 0.9 => EffortLevel::High,
            _ => EffortLevel::Max,
        }
        .budget();
        let operator = if required {
            defaults.tool_thinking_token_budget
        } else {
            None
        }
        .or(defaults.thinking_token_budget)
        .filter(|v| *v != 0)
        .map(|v| v as usize);
        // ASSISTANT THINK <data> END ASSISTANT TEXT <answer> END EOS.
        let room = if visible || self.budget.is_some() {
            max.saturating_sub(8)
        } else {
            max.saturating_sub(8).min(max / 2)
        };
        let limit = self.budget.or(operator).into_iter().chain(ceiling).min();
        if self.budget.is_some() && limit.is_some_and(|n| n > room) {
            return Err(invalid(
                "thinking_token_budget",
                "no room for the transition and answer within max_tokens",
            ));
        }
        Ok((effort, limit.unwrap_or(room).min(room)))
    }
}

/// Agents send one set of template settings to every model. The Inkling format
/// always keeps earlier thinking, and reads no setting that is not handled
/// elsewhere. Refuse only what would ask for a different prompt.
fn template_setting(field: &str, value: &RawValue) -> Result<(), ApiError> {
    let param = format!("chat_template_kwargs.{field}");
    if crate::serve::api::engine::RESERVED_TEMPLATE_KWARGS.contains(&field) {
        return Err(invalid(&param, "this name belongs to the request itself"));
    }
    if field == "preserve_thinking" && !matches!(value.get(), "true" | "null") {
        return Err(invalid(
            &param,
            "Inkling always keeps earlier thinking in the prompt; send true or omit this setting",
        ));
    }
    Ok(())
}

// Keep messages on S1's raw, duplicate-checking path (including object arguments
// and integers wider than u64). Do not round-trip history through Value.
fn options(body: &[u8]) -> Result<(ChatCompletionRequest, Controls, Chat), ApiError> {
    let Fields(fields) = serde_json::from_slice(body).map_err(|e| invalid("body", e))?;
    let messages = fields
        .get("messages")
        .ok_or_else(|| invalid("messages", "missing messages"))?;
    let chat = Chat::from_history(messages, fields.get("tools").copied())
        .map_err(|e| invalid("messages", e))?;
    let mut params = serde_json::Map::new();
    let mut controls = Controls::default();
    for (key, raw) in fields {
        match key.as_str() {
            "messages" => {
                params.insert(key, Value::Array(Vec::new()));
            }
            "reasoning_effort"
            | "enable_thinking"
            | "hf2q_enable_thinking"
            | "thinking_token_budget" => controls.set(&key, raw)?,
            "reasoning" | "chat_template_kwargs" => {
                let Fields(nested) =
                    serde_json::from_str(raw.get()).map_err(|e| invalid(&key, e))?;
                for (field, value) in nested {
                    let known = if key == "reasoning" {
                        matches!(field.as_str(), "enabled" | "effort" | "max_tokens")
                    } else {
                        matches!(
                            field.as_str(),
                            "thinking"
                                | "enable_thinking"
                                | "reasoning_effort"
                                | "thinking_token_budget"
                        )
                    };
                    if known {
                        controls.set(&field, value)?;
                    } else if key == "chat_template_kwargs" {
                        template_setting(&field, value)?;
                    } else {
                        return Err(unsupported(&format!("{key}.{field}")));
                    }
                }
            }
            _ => {
                let value: Value = serde_json::from_str(raw.get()).map_err(|e| invalid(&key, e))?;
                if value.is_null()
                    && matches!(
                        key.as_str(),
                        "temperature"
                            | "top_p"
                            | "top_k"
                            | "min_p"
                            | "repetition_penalty"
                            | "tool_choice"
                    )
                {
                    return Err(invalid(
                        &key,
                        "provide an explicit value or omit this field",
                    ));
                }
                params.insert(key, value);
            }
        }
    }
    let req = serde_json::from_value(Value::Object(params)).map_err(|e| invalid("body", e))?;
    Ok((req, controls, chat))
}

pub(super) struct Request {
    pub prompt: Vec<u32>,
    pub images: Vec<Picture>,
    pub prior_calls: usize,
    pub model: String,
    pub stream: bool,
    pub usage: bool,
    pub effort: f64,
    pub budget: usize,
    pub sampling: SamplingParams,
    pub bias: Vec<(usize, f32)>,
    pub frequency: f32,
    pub presence: f32,
    pub stop: Vec<String>,
    pub constraints: Constraints,
}

fn sampling(
    req: &ChatCompletionRequest,
    d: &Defaults,
    max_tokens: usize,
) -> Result<SamplingParams, ApiError> {
    let mut params = SamplingParams {
        temperature: req.temperature.or(d.temperature).map_or(1., f64::from),
        top_p: req.top_p.or(d.top_p).map_or(1., f64::from),
        top_k: req.top_k.or(d.top_k).unwrap_or(0) as usize,
        min_p: req.min_p.or(d.min_p).map_or(0., f64::from),
        repetition_penalty: req
            .repetition_penalty
            .or(d.repetition_penalty)
            .map_or(1., f64::from),
        max_tokens,
        seed: req.seed,
    };
    for (field, valid) in [
        ("temperature", (0.0..=2.0).contains(&params.temperature)),
        ("top_p", (0.0..=1.0).contains(&params.top_p)),
        ("min_p", (0.0..=1.0).contains(&params.min_p)),
        (
            "repetition_penalty",
            params.repetition_penalty.is_finite() && params.repetition_penalty > 0.,
        ),
        (
            "frequency_penalty",
            (-2.0..=2.0).contains(&req.frequency_penalty.unwrap_or_default()),
        ),
        (
            "presence_penalty",
            (-2.0..=2.0).contains(&req.presence_penalty.unwrap_or_default()),
        ),
    ] {
        if !valid {
            return Err(invalid(field, "out of range"));
        }
    }
    // Draw entropy once per sampled request. The sampler then computes each
    // draw from (effective seed, committed token count), never a shared cursor.
    if params.temperature >= crate::serve::sampler_pure::SAMPLING_EPS {
        params.seed.get_or_insert_with(rand::random);
    }
    Ok(params)
}

pub(super) fn prepare(
    body: &[u8],
    context: usize,
    defaults: &Defaults,
    vocab: &Vocabulary,
    config: &crate::serve::api::state::ServerConfig,
) -> Result<Request, ApiError> {
    prepare_named(
        body,
        context,
        defaults,
        vocab,
        config,
        true,
        super::known_model,
    )
}

pub(super) fn prepare_named(
    body: &[u8],
    context: usize,
    defaults: &Defaults,
    vocab: &Vocabulary,
    config: &crate::serve::api::state::ServerConfig,
    projector: bool,
    accepts: impl FnOnce(&str) -> bool,
) -> Result<Request, ApiError> {
    let (mut req, mut controls, mut chat) = options(body)?;
    if !accepts(&req.model) {
        return Err(ApiError::model_not_found(&req.model));
    }
    for (key, value) in &req.extra {
        match key.as_str() {
            "n" if value.as_u64() == Some(1) => (),
            "user" if value.is_string() => (),
            "store" if value.as_bool() == Some(false) => (),
            "modalities" if *value == json!(["text"]) => (),
            _ => return Err(unsupported(key)),
        }
    }
    if req.logprobs == Some(true) || req.top_logprobs.is_some() {
        return Err(unsupported("logprobs"));
    }
    if req
        .hf2q_overflow_policy
        .is_some_and(|v| !matches!(v, OverflowPolicy::Reject))
    {
        return Err(unsupported("hf2q_overflow_policy"));
    }
    let maximum = req.max_completion_tokens.or(req.max_tokens);
    if maximum == Some(0) {
        return Err(invalid("max_tokens", "expected a positive output limit"));
    }
    crate::serve::api::gcd_policy::apply_gcd_policy(config, &mut req)?;
    if let Some(enabled) = req.hf2q_enable_thinking {
        merge(&mut controls.enabled, enabled, "hf2q_enable_thinking")?;
    }
    let constraints = Constraints::compile(&req, vocab)?;
    chat.prepare_completion(controls.level(), !constraints.tools.is_empty())
        .map_err(|e| invalid("messages", e))?;
    let media = media::inspect(&chat, projector)?;
    let prompt = vocab
        .tokenizer
        .render(&chat, &media.sizes)
        .map_err(|e| invalid("messages", e))?;
    drop(chat);
    let remaining = context.saturating_sub(prompt.ids.len());
    let max = maximum.unwrap_or(512.min(remaining));
    if max > remaining || max == 0 {
        return Err(ApiError::context_length_exceeded(
            context,
            prompt.ids.len().saturating_add(max.max(1)),
        ));
    }
    let (effort, budget) = controls.resolve(defaults, constraints.required, max)?;
    let sampling = sampling(&req, defaults, max)?;
    let stop = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    if stop.len() > 4 || stop.iter().any(|s| s.is_empty() || s.len() > 4096) {
        return Err(invalid(
            "stop",
            "expected up to four nonempty strings of at most 4096 bytes",
        ));
    }
    let mut bias = Vec::new();
    for (key, value) in req.logit_bias.into_iter().flatten() {
        let id: u32 = key.parse().map_err(|e| invalid("logit_bias", e))?;
        if id >= TOKENS || key != id.to_string() || !(-100.0..=100.0).contains(&value) {
            return Err(invalid("logit_bias", "invalid token or bias"));
        }
        bias.push((id as usize, value));
    }
    Ok(Request {
        prior_calls: prompt
            .next_call_index()
            .map_err(|e| invalid("messages", e))?,
        images: media.bind(prompt.images),
        prompt: prompt.ids,
        model: req.model,
        stream: req.stream.unwrap_or(false),
        usage: req
            .stream_options
            .and_then(|o| o.include_usage)
            .unwrap_or(false),
        effort,
        budget,
        sampling,
        bias,
        frequency: req.frequency_penalty.unwrap_or_default(),
        presence: req.presence_penalty.unwrap_or_default(),
        stop,
        constraints,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls(fields: &str) -> Result<Controls, ApiError> {
        options(format!("{{\"model\":\"m\",\"messages\":[],{fields}}}").as_bytes()).map(|v| v.1)
    }

    #[test]
    fn malformed_efforts_and_alias_conflicts_fail_before_rendering() {
        for value in [
            "null", "true", "false", "-0.01", "1", "0.991", "\"0.2\"", "[]", "{}", "\"off\"",
        ] {
            for field in [
                format!("\"reasoning_effort\":{value}"),
                format!("\"reasoning\":{{\"effort\":{value}}}"),
            ] {
                let e = controls(&field).err().unwrap();
                assert_eq!(e.status, 400);
                assert_eq!(e.error.param.as_deref(), Some("reasoning_effort"));
            }
        }
        for fields in [
            r#""reasoning_effort":"low","reasoning":{"effort":0.7}"#,
            r#""reasoning":{"enabled":true,"enabled":false}"#,
            r#""hf2q_enable_thinking":false,"chat_template_kwargs":{"enable_thinking":true}"#,
            r#""chat_template_kwargs":{"thinking":true,"enable_thinking":false}"#,
            r#""chat_template_kwargs":{"thinking":"true"}"#,
            r#""reasoning":{"thinking":true}"#,
            r#""thinking_token_budget":4,"reasoning":{"max_tokens":5}"#,
        ] {
            assert!(controls(fields).is_err());
        }
    }

    #[test]
    fn omp_template_switches_preserve_the_requested_level() {
        let active = controls(
            r#""chat_template_kwargs":{"thinking":true,"enable_thinking":true},"enable_thinking":true,"reasoning_effort":"low""#,
        )
        .unwrap();
        assert_eq!(
            active.resolve(&Defaults::default(), false, 4096).unwrap(),
            (0.2, 512)
        );
        let off = controls(r#""chat_template_kwargs":{"thinking":false}"#).unwrap();
        assert_eq!(
            off.resolve(&Defaults::default(), false, 4096).unwrap(),
            (0., 512)
        );
        assert_eq!(off.resolve(&Defaults::default(), true, 256).unwrap().1, 128);
        assert_eq!(off.resolve(&Defaults::default(), false, 64).unwrap().1, 0);
        let hard = controls(r#""reasoning_effort":"high","thinking_token_budget":0"#).unwrap();
        assert_eq!(
            hard.resolve(&Defaults::default(), false, 4096).unwrap().1,
            0
        );
    }

    #[test]
    fn user_and_constrained_tool_budgets_are_independently_capped() {
        let d = Defaults {
            thinking_token_budget: Some(1000),
            tool_thinking_token_budget: Some(40),
            ..Default::default()
        };
        let c = controls(r#""reasoning_effort":"low","reasoning":{"effort":0.2}"#).unwrap();
        assert_eq!(c.resolve(&d, false, 2048).unwrap(), (0.2, 512));
        assert_eq!(c.resolve(&d, true, 2048).unwrap(), (0.2, 40));
        assert_eq!(c.resolve(&d, true, 1).unwrap().1, 0);
        let client = controls(r#""reasoning":{"effort":0.99,"max_tokens":60}"#).unwrap();
        assert_eq!(client.resolve(&d, true, 128).unwrap(), (0.99, 60));
        assert!(client.resolve(&d, true, 60).is_err());
        assert!(
            controls(r#""reasoning_effort":"minimal","reasoning":{"enabled":true}"#)
                .unwrap()
                .resolve(&d, false, 128)
                .is_err()
        );
    }

    #[test]
    fn sampling_does_not_restore_defaults_over_explicit_zeroes() {
        let (req, _, _) = options(br#"{"model":"m","messages":[],"top_p":0.3,"temperature":0,"top_k":0,"min_p":0,"seed":0}"#).unwrap();
        let d = Defaults {
            temperature: Some(0.9),
            top_p: Some(0.7),
            top_k: Some(32),
            min_p: Some(0.2),
            repetition_penalty: Some(1.5),
            ..Default::default()
        };
        let p = sampling(&req, &d, 32).unwrap();
        assert_eq!(
            (p.temperature, p.top_k, p.min_p, p.seed),
            (0., 0, 0., Some(0))
        );
        assert_eq!((p.top_p as f32, p.repetition_penalty), (0.3, 1.5));
    }
}
