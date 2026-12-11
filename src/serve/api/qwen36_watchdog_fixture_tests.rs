//! Deterministic, privacy-safe reproduction fixture for the Qwen 3.6
//! long-prefill watchdog incident.
//!
//! The original OpenCode request logged only its rendered token and tool
//! counts; its private message text and dynamically assembled tool schemas
//! were not persisted. This test deliberately generates a public equivalent
//! and verifies it through the exact GGUF chat template and tokenizer used by
//! production serving. No model tensors or Metal kernels are loaded.

use super::engine::{
    render_chat_prompt_with_tools, render_chat_prompt_with_tools_generation_prompt,
};
use super::schema::{ChatCompletionRequest, ChatMessage, MessageContent, Tool, ToolFunction};
use crate::inference::models::qwen35::tokenizer::build_tokenizer_from_gguf;
use mlx_native::gguf::GgufFile;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

const MODEL_ENV: &str = "HF2Q_QWEN36_WATCHDOG_FIXTURE_MODEL";
const OUTPUT_ENV: &str = "HF2Q_QWEN36_WATCHDOG_FIXTURE_OUTPUT";
const SHORT_OUTPUT_ENV: &str = "HF2Q_QWEN36_WATCHDOG_SHORT_FIXTURE_OUTPUT";
const MODEL_ID: &str = "qwen36-abliterix-t63-APEX";
const TOOL_COUNT: usize = 347;
const TARGET_PROMPT_TOKENS: usize = 87_972;
const STABLE_PROMPT_TOKENS: usize = 87_965;
const SHORT_PROMPT_TOKENS: usize = 552;
// Calibrated after client JSON-object order became part of the chat-template
// wire contract. Preserving each three-property tool schema adds exactly 28
// tokens per tool versus the historical key-sorted rendering, so the public
// payload needs 9,716 fewer one-token padding repetitions (28 * 347) while
// retaining the same 87,972-token target and stable generation boundary.
const LONG_PADDING_REPETITIONS: usize = 46_406;
// Production preserves historical thinking wrappers; keep the short lane at
// 552 tokens by accounting for that policy before adding one-token padding.
const SHORT_PADDING_REPETITIONS: usize = 492;
const REQUEST_SHA256: &str = "3558d4f4b251ed833ee7da1b037fa3f241a4309590d45930b525b690f543a31e";
const RUNTIME_REQUEST_SHA256: &str =
    "303261182d141d2fb8bef2d441e495996f116a8314004ce52737bc9a3034ae28";
const HISTORICAL_REQUEST_SHA256: &str =
    "6671a0c89b8d4935caa4b87bee08361c5b8727ec557e9edb05947ad90c94c13d";
const HISTORICAL_RUNTIME_REQUEST_SHA256: &str =
    "ec53ffc6f71028484dbded593bcdbbbfa905b07a44051c222a44c25d8c9f39e2";
const TOOLS_SHA256: &str = "586e09658c8d4d69b1ad451c8218199e405eeb72de4e550741730e83ed653766";
const SHORT_REQUEST_SHA256: &str =
    "082e435421bc351f97656a2f75cce936aa3e0f8bbddebcb70b7e1bb0de0c457d";
const TEMPLATE_SHA256: &str = "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259";
const SYSTEM_TEXT: &str = "You are exercising a deterministic public Qwen 3.6 serving reliability fixture. Use only the declared fixture tools when a tool is required.";
const USER_PREFIX: &str =
    "Reliability fixture payload follows. Preserve service responsiveness while processing it.\n";

fn fixture_tools() -> Vec<Tool> {
    (0..TOOL_COUNT)
        .map(|index| Tool {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: format!("fixture_tool_{index:03}"),
                description: Some(format!(
                    "Deterministic public workspace inspection fixture tool {index:03}."
                )),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Public workspace-relative path"
                        },
                        "line": {
                            "type": "integer",
                            "description": "One-based source line"
                        },
                        "include_hidden": {
                            "type": "boolean",
                            "description": "Whether hidden entries are included"
                        }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                })),
            },
        })
        .collect()
}

fn fixture_messages(repetitions: usize) -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(SYSTEM_TEXT.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text(format!(
                "{USER_PREFIX}{}\nCall fixture_tool_346 with path src/serve/api/engine.rs.",
                " x".repeat(repetitions)
            ))),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ]
}

fn short_fixture_messages(repetitions: usize) -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(
                "You are the short live lane in a deterministic Qwen scheduler reliability fixture."
                    .to_string(),
            )),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".to_string(),
            content: Some(MessageContent::Text(
                "Ready for the bounded scheduler check.".to_string(),
            )),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text(format!(
                "Short-lane padding follows.{}\nRespond with exactly OK.",
                " x".repeat(repetitions)
            ))),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ]
}

fn fixture_request(messages: &[ChatMessage], tools: &[Tool]) -> Value {
    json!({
        "hf2q_enable_thinking": false,
        "max_tokens": 8192,
        "messages": messages,
        "model": MODEL_ID,
        "parallel_tool_calls": false,
        "repetition_penalty": 1.0,
        "seed": 1234,
        "stream": true,
        "temperature": 0,
        "tool_choice": {
            "type": "function",
            "function": {"name": "fixture_tool_346"}
        },
        "tools": tools
    })
}

fn short_fixture_request(messages: &[ChatMessage]) -> Value {
    json!({
        "hf2q_enable_thinking": false,
        "max_tokens": 64,
        "messages": messages,
        "model": MODEL_ID,
        "repetition_penalty": 1.0,
        "seed": 1234,
        "stream": true,
        "temperature": 0
    })
}

fn canonical_json(value: &Value) -> Vec<u8> {
    fn sort_keys(value: &Value) -> Value {
        match value {
            Value::Object(object) => {
                let mut keys: Vec<_> = object.keys().collect();
                keys.sort_unstable();
                let mut sorted = serde_json::Map::with_capacity(keys.len());
                for key in keys {
                    sorted.insert(key.clone(), sort_keys(&object[key]));
                }
                Value::Object(sorted)
            }
            Value::Array(values) => Value::Array(values.iter().map(sort_keys).collect()),
            other => other.clone(),
        }
    }

    serde_json::to_vec(&sort_keys(value)).expect("serialize canonical fixture JSON")
}

// The harness sends canonical JSON, not the insertion-ordered builder values.
// Replay those exact bytes through the same typed boundary as serving before
// rendering: preserved parameter-key order is part of the template input.
fn fixture_wire_request(request: &Value) -> ChatCompletionRequest {
    serde_json::from_slice(&canonical_json(request)).expect("parse canonical fixture request")
}

fn sha256_json(value: &Value) -> String {
    hex::encode(Sha256::digest(canonical_json(value)))
}

#[test]
fn public_watchdog_fixture_bytes_are_stable_without_a_model() {
    let tools = fixture_tools();
    let request = fixture_request(&fixture_messages(LONG_PADDING_REPETITIONS), &tools);
    let short_request = short_fixture_request(&short_fixture_messages(SHORT_PADDING_REPETITIONS));
    assert_eq!(sha256_json(&request), REQUEST_SHA256);
    assert_eq!(
        sha256_json(&serde_json::to_value(&tools).expect("serialize tools")),
        TOOLS_SHA256
    );
    assert_eq!(sha256_json(&short_request), SHORT_REQUEST_SHA256);
}

#[test]
fn public_watchdog_fixture_consumers_share_the_canonical_digests() {
    let watchdog = include_str!("../../../scripts/test_qwen36_prefill_watchdog.sh");
    let cancellation = include_str!("../../../scripts/test_qwen36_prefill_cancellation.sh");
    let deepseek_overlap = include_str!("../../../scripts/test_deepseek4_interactive_overlap.sh");
    let release_gate = include_str!("../../../scripts/run_agentic_cache_release_gate.sh");
    // `.github/` is excluded from the published crate (Cargo.toml `exclude`),
    // so the workflow files are read at run time from the source checkout and
    // these two checks are skipped when the test runs from a packaged crate.
    let workflow = |name: &str| {
        std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(".github/workflows")
                .join(name),
        )
        .ok()
    };
    let model_qualification_workflow = workflow("cache-lifecycle.yml");
    let release_workflow = workflow("release.yml");

    for (name, script) in [
        ("watchdog", watchdog),
        ("cancellation", cancellation),
        ("deepseek overlap", deepseek_overlap),
        ("release gate", release_gate),
    ] {
        assert!(
            script.contains(REQUEST_SHA256),
            "{name} must pin the canonical long fixture digest"
        );
        assert!(
            !script.contains(HISTORICAL_REQUEST_SHA256),
            "{name} must reject the historical key-sorted fixture digest"
        );
    }
    if let Some(model_qualification_workflow) = model_qualification_workflow {
        assert!(
            model_qualification_workflow.contains("scripts/run_agentic_cache_release_gate.sh"),
            "model qualification workflow must invoke the gate that owns the fixture digest"
        );
    }
    if let Some(release_workflow) = release_workflow {
        assert!(
            !release_workflow.contains(REQUEST_SHA256),
            "release workflow must not own model-qualification fixture digests"
        );
    }
    for (name, script) in [("watchdog", watchdog), ("cancellation", cancellation)] {
        assert!(
            script.contains(RUNTIME_REQUEST_SHA256),
            "{name} must pin the max_tokens=64 runtime request digest"
        );
        assert!(
            !script.contains(HISTORICAL_RUNTIME_REQUEST_SHA256),
            "{name} must reject the historical max_tokens=64 request digest"
        );
    }
}

/// Header/tokenizer-only pin for the public 347-tool reproduction. The test
/// is ignored because it requires the local 25 GiB GGUF file, although it
/// reads only metadata and tokenizer tables.
#[test]
#[ignore = "requires HF2Q_QWEN36_WATCHDOG_FIXTURE_MODEL pointing at the canonical GGUF"]
fn public_347_tool_fixture_renders_to_exact_87972_tokens() {
    let model = std::env::var(MODEL_ENV).expect("set fixture GGUF path");
    let model = Path::new(&model);
    assert!(model.is_file(), "fixture GGUF does not exist: {model:?}");
    let gguf = GgufFile::open(model).expect("open fixture GGUF metadata");
    let tokenizer = build_tokenizer_from_gguf(&gguf).expect("build GGUF tokenizer");
    let template = gguf
        .metadata_string("tokenizer.chat_template")
        .expect("canonical GGUF chat template");
    let tools = fixture_tools();
    let registration = super::registry::find_for("qwen3.6").expect("Qwen registration");
    // Match the HTTP handler's append-only history policy, not the raw
    // renderer's default. These canonical requests have no explicit kwargs.
    let template_kwargs =
        super::handlers::resolve_api_template_kwargs(Some(&registration), None, None);

    let token_count = |repetitions: usize| {
        let request = fixture_request(&fixture_messages(repetitions), &tools);
        let wire = fixture_wire_request(&request);
        let rendered = render_chat_prompt_with_tools(
            template,
            &wire.messages,
            wire.tools.as_deref(),
            false,
            template_kwargs.as_ref(),
        )
        .expect("render canonical fixture through production template");
        tokenizer
            .encode(rendered, false)
            .expect("tokenize fixture through production tokenizer")
            .len()
    };

    let base_tokens = token_count(0);
    assert!(
        base_tokens < TARGET_PROMPT_TOKENS,
        "347-tool fixture already exceeds target: {base_tokens}"
    );
    // The first ` x` merges with USER_PREFIX's trailing newline boundary;
    // after that boundary every repetition contributes exactly one token.
    let repetitions = TARGET_PROMPT_TOKENS - base_tokens - 1;
    assert_eq!(repetitions, LONG_PADDING_REPETITIONS);
    assert_eq!(
        token_count(repetitions),
        TARGET_PROMPT_TOKENS,
        "the fixed ` x` tail must contribute exactly one token per repetition"
    );

    let messages = fixture_messages(repetitions);
    let request = fixture_request(&messages, &tools);
    let wire = fixture_wire_request(&request);
    let full = render_chat_prompt_with_tools_generation_prompt(
        template,
        &wire.messages,
        wire.tools.as_deref(),
        false,
        template_kwargs.as_ref(),
        true,
    )
    .expect("render full Qwen fixture");
    let stable = render_chat_prompt_with_tools_generation_prompt(
        template,
        &wire.messages,
        wire.tools.as_deref(),
        false,
        template_kwargs.as_ref(),
        false,
    )
    .expect("render Qwen fixture without generation cue");
    let full_tokens = tokenizer
        .encode(full, false)
        .expect("tokenize full fixture");
    let stable_tokens = tokenizer
        .encode(stable, false)
        .expect("tokenize stable fixture");
    let common_prefix_tokens = full_tokens
        .get_ids()
        .iter()
        .zip(stable_tokens.get_ids())
        .take_while(|(left, right)| left == right)
        .count();
    assert_eq!(stable_tokens.len(), STABLE_PROMPT_TOKENS);
    assert_eq!(common_prefix_tokens, STABLE_PROMPT_TOKENS);
    assert!(full_tokens.get_ids().starts_with(stable_tokens.get_ids()));
    let mut runtime_request = request.clone();
    runtime_request["max_tokens"] = json!(64);
    let runtime_wire = fixture_wire_request(&runtime_request);
    let runtime_prompt = render_chat_prompt_with_tools(
        template,
        &runtime_wire.messages,
        runtime_wire.tools.as_deref(),
        false,
        template_kwargs.as_ref(),
    )
    .expect("render canonical runtime fixture");
    let runtime_tokens = tokenizer
        .encode(runtime_prompt, false)
        .expect("tokenize canonical runtime fixture");
    assert_eq!(runtime_tokens.get_ids(), full_tokens.get_ids());
    eprintln!(
        "Qwen fixture stable layout: full={} without_cue={} common_prefix={}",
        full_tokens.len(),
        stable_tokens.len(),
        common_prefix_tokens
    );

    let tools_value = serde_json::to_value(&tools).expect("serialize tools");
    if let Some(output) = std::env::var_os(OUTPUT_ENV) {
        std::fs::write(&output, canonical_json(&request)).expect("write fixture request JSON");
    }

    let short_token_count = |repetitions: usize| {
        let request = short_fixture_request(&short_fixture_messages(repetitions));
        let wire = fixture_wire_request(&request);
        let rendered = render_chat_prompt_with_tools(
            template,
            &wire.messages,
            wire.tools.as_deref(),
            false,
            template_kwargs.as_ref(),
        )
        .expect("render canonical short fixture through production template");
        tokenizer
            .encode(rendered, false)
            .expect("tokenize short fixture through production tokenizer")
            .len()
    };
    let short_base_tokens = short_token_count(0);
    assert!(short_base_tokens < SHORT_PROMPT_TOKENS);
    let short_repetitions = SHORT_PROMPT_TOKENS - short_base_tokens;
    assert_eq!(short_repetitions, SHORT_PADDING_REPETITIONS);
    assert_eq!(
        short_token_count(short_repetitions),
        SHORT_PROMPT_TOKENS,
        "the short public fixture must render to the original 552-token shape"
    );
    let short_request = short_fixture_request(&short_fixture_messages(short_repetitions));
    if let Some(output) = std::env::var_os(SHORT_OUTPUT_ENV) {
        std::fs::write(&output, canonical_json(&short_request))
            .expect("write short fixture request JSON");
    }
    let template_sha256 = hex::encode(Sha256::digest(template.as_bytes()));
    assert_eq!(sha256_json(&request), REQUEST_SHA256);
    assert_eq!(sha256_json(&tools_value), TOOLS_SHA256);
    assert_eq!(sha256_json(&short_request), SHORT_REQUEST_SHA256);
    assert_eq!(template_sha256, TEMPLATE_SHA256);
    eprintln!(
        "qwen36_watchdog_fixture repetitions={repetitions} prompt_tokens={TARGET_PROMPT_TOKENS} tools={TOOL_COUNT} request_sha256={} tools_sha256={} short_repetitions={short_repetitions} short_prompt_tokens={SHORT_PROMPT_TOKENS} short_request_sha256={} template_sha256={template_sha256}",
        sha256_json(&request),
        sha256_json(&tools_value),
        sha256_json(&short_request),
    );
}
