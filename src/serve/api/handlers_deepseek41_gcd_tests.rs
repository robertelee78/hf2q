//! E8: bind the same normalized request, family registration, tokenizer and
//! budget as the handler, without admitting an unqualified model to serving.
use super::*;
use crate::serve::api::{
    engine::{GrammarKind, ToolCallPolicy},
    engine_deepseek4::sampling::flash1017::Flash1017Sampler,
    gcd_policy::apply_gcd_policy,
    grammar::request::{
        compile_request_output_constraint_with_tokenizer,
        validate_request_output_constraint_before_model, validate_tool_request,
    },
    schema::ToolChoiceValue,
    state::ServerConfig,
    token_text::token_bytes_table,
};
use serde_json::{json, Value};
use tokenizers::Tokenizer;

#[path = "handlers_deepseek41_gcd_converted.rs"]
mod converted;

const MODEL: &str = "DeepSeek-V4.1-Flash-1017";
const REG: Option<&registry::ModelRegistration> = Some(&registry::DEEPSEEK41);
const OPEN: &str = "<｜DSML｜ calls>\n";
const BODY: &str = "<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
const REFUSAL: &str = "I cannot fulfill this request";

fn tools() -> Value {
    json!([{"type":"function", "function":{"name":"read_file","parameters":{
        "type":"object","properties":{"path":{"type":"string","enum":["src/lib.rs"]}},
        "required":["path"],"additionalProperties":false
    }}}])
}

fn schema() -> Value {
    json!({"type":"object", "properties":{"decision":{"type":"string","enum":["allow"]}},
        "required":["decision"],"additionalProperties":false})
}

fn locked() -> ServerConfig {
    ServerConfig {
        gcd_schema_locked: true,
        gcd_schema_grammar: Some(grammar::json_schema::schema_to_gbnf(&schema()).unwrap()),
        ..Default::default()
    }
}

fn body(extra: Value) -> Value {
    let mut body = json!({"model":MODEL,"messages":[{"role":"user","content":"inspect"}],"max_tokens":20,"seed":42,"temperature":0.0});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn bind(config: &ServerConfig, tokenizer: &Tokenizer, extra: Value) -> (String, SamplingParams) {
    let mut req: ChatCompletionRequest = serde_json::from_value(body(extra)).unwrap();
    apply_gcd_policy(config, &mut req).unwrap();
    assert!(req.extra.is_empty());
    let choice = validate_tool_request(&req).unwrap();
    validate_request_output_constraint_before_model(&req, &choice).unwrap();
    let output =
        compile_request_output_constraint_with_tokenizer(&req, &choice, tokenizer).unwrap();
    let tools =
        compile_tool_grammar_for_request(&req, &choice, REG, output.grammar.is_some()).unwrap();
    let (grammar, kind) =
        select_effective_grammar(tools, tool_grammar_kind_for(&choice), output.grammar);
    grammar::request::validate_stop_with_constraint(&req, grammar.is_some()).unwrap();
    let controls = reasoning_controls_from_request(&req, REG).unwrap();
    let thinking = resolve_api_enable_thinking(controls.thinking_enabled_override(), true);
    let kwargs = resolve_api_template_kwargs(REG, None, controls.effort);
    let prompt = render_chat_prompt_or_400(
        engine::ChatEncoding::for_model(REG, ""),
        &req.messages,
        req.tools
            .as_deref()
            .filter(|_| !matches!(choice, ToolChoiceValue::None)),
        thinking,
        kwargs.as_ref(),
    )
    .unwrap();
    let forced = registry::prompt_seeds_reasoning_open(&prompt, REG.unwrap());
    assert_eq!(forced, thinking);
    let (max_tokens, temperature, top_p) = controls.sampling(&req, true, thinking);
    let budget = resolve_thinking_budget_policy(
        REG,
        ReasoningChannel::DeepSeekTier,
        &controls,
        forced,
        &choice,
        max_tokens,
        qwen_tool_chain_state(&req.messages),
        None,
        None,
        false,
        true,
        |text| {
            tokenizer
                .encode(text, false)
                .map(|enc| Arc::new(enc.get_ids().to_vec()))
                .map_err(|e| e.to_string())
        },
    )
    .unwrap();
    let token_bytes = grammar
        .as_ref()
        .map(|_| Arc::new(token_bytes_table(tokenizer, tokenizer.get_vocab_size(true))));
    (
        prompt,
        SamplingParams {
            grammar,
            grammar_kind: kind,
            grammar_lazy: output.lazy,
            token_bytes,
            tool_call_policy: match kind {
                GrammarKind::ResponseFormat => ToolCallPolicy::Auto,
                GrammarKind::ToolCallBodyAuto => ToolCallPolicy::AutoLazyGrammar,
                GrammarKind::ToolCallBodyRequired => ToolCallPolicy::Constrained,
            },
            parallel_tool_calls: effective_parallel_tool_calls(&req, &choice, REG),
            reasoning_forced_open: forced,
            thinking_token_budget: budget.thinking_budget,
            reasoning_end_tokens: budget.reasoning_end_tokens,
            reasoning_close_tokens: budget.reasoning_close_tokens,
            max_tokens,
            temperature,
            top_p,
            seed: req.seed,
            top_k: req.top_k.unwrap_or(0) as usize,
            min_p: req.min_p.unwrap_or_default(),
            repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            frequency_penalty: req.frequency_penalty.unwrap_or_default(),
            presence_penalty: req.presence_penalty.unwrap_or_default(),
            logit_bias: req
                .logit_bias
                .unwrap_or_default()
                .into_iter()
                .map(|(key, bias)| (key.parse().unwrap(), bias))
                .collect(),
            ..Default::default()
        },
    )
}

fn tokenizer(pieces: &[&str]) -> Tokenizer {
    use tokenizers::{models::bpe::BPE, AddedToken};
    let mut tokenizer = Tokenizer::new(BPE::default());
    tokenizer.add_tokens(
        &pieces
            .iter()
            .map(|s| AddedToken::from(*s, false))
            .collect::<Vec<_>>(),
    );
    tokenizer
}

#[test]
fn seeded_reasoning_masks_merged_invalid_suffixes_before_greedy_or_sampled_selection() {
    let tok = tokenizer(&[
        "eos",
        "look",
        "</think>wrong",
        "</think>ri",
        "ght",
        "right",
        "wrong",
        "</think>",
    ]);
    for temperature in [0.0, 0.7] {
        let (_, params) = bind(
            &ServerConfig::default(),
            &tok,
            json!({"structured_outputs":{"choice":["right"]},"temperature":temperature,"top_k":1}),
        );
        let mut sampler = Flash1017Sampler::new(&params, &[0]).unwrap();
        let mut generated = vec![];
        for (preferred, expected) in [(1, 1), (2, 3), (6, 4), (6, 0)] {
            let mut row = [-10.0; 8];
            row[expected] = 10.0;
            row[preferred] = 100.0;
            if generated.is_empty() {
                row[0] = 200.0;
            }
            let id = sampler.sample(&mut row, &generated).unwrap().0;
            assert_eq!(id, expected as u32);
            generated.push(id);
        }
        sampler.finish("stop").unwrap();
    }
}

#[test]
fn seeded_auto_ignores_reasoning_then_arms_on_split_spaced_marker() {
    let tok = tokenizer(&[
        "eos",
        OPEN,
        "</think><｜DS",
        "ML｜ calls>wrong",
        "ML｜ calls>\n",
        BODY,
        "</think>",
    ]);
    let (_, params) = bind(
        &ServerConfig::default(),
        &tok,
        json!({"tools":tools(),"tool_choice":"auto"}),
    );
    let mut sampler = Flash1017Sampler::new(&params, &[0]).unwrap();
    let mut generated = vec![];
    for expected in [1, 2, 4, 5] {
        let mut row = [0.0; 7];
        row[expected] = 10.0;
        if expected == 4 {
            row[3] = 100.0;
        }
        let id = sampler.sample(&mut row, &generated).unwrap().0;
        assert_eq!(id, expected as u32);
        generated.push(id);
    }
    assert!(sampler.tool_complete());
    sampler.finish("tool_calls").unwrap();
}

#[test]
fn flash_auto_allows_a_second_invoke_until_the_outer_close_unless_opted_out() {
    let close = "</｜DSML｜ calls>";
    let invoke = BODY.strip_suffix(close).unwrap();
    let tok = tokenizer(&["eos", OPEN, invoke, close]);
    for requested in [None, Some(false), Some(true)] {
        let mut extra = json!({"tools":tools(), "hf2q_enable_thinking":false});
        if let Some(value) = requested {
            extra["parallel_tool_calls"] = json!(value);
        }
        let (_, params) = bind(&ServerConfig::default(), &tok, extra);
        let mut sampler = Flash1017Sampler::new(&params, &[0]).unwrap();
        let mut generated = Vec::new();
        let expected: &[u32] = if requested == Some(false) {
            &[1, 2, 3]
        } else {
            &[1, 2, 2, 3]
        };
        for &id in expected {
            assert!(!sampler.tool_complete());
            let mut row = [0.0, 0.0, 10.0, 5.0];
            if generated.is_empty() || generated.len() == 3 {
                row[id as usize] = 20.0;
            }
            let sampled = sampler.sample(&mut row, &generated).unwrap().0;
            assert_eq!(sampled, id, "{requested:?}");
            generated.push(sampled);
        }
        assert!(sampler.tool_complete());
        sampler.finish("tool_calls").unwrap();
    }
}

#[test]
fn reasoning_close_is_not_an_answer_token_and_public_trigger_ignores_hidden_text() {
    let tok = tokenizer(&["eos", "</think>", "yes", "no"]);
    for extra in [
        json!({"grammar":"root ::= <[2]>"}),
        json!({"grammar":"root ::= \"yes\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"yes"}]}),
    ] {
        let (_, params) = bind(&ServerConfig::default(), &tok, extra);
        let mut sampler = Flash1017Sampler::new(&params, &[0]).unwrap();
        let mut generated = vec![];
        for expected in [2, 1, 2, 0] {
            let mut row = [0.0; 4];
            row[expected] = 100.0;
            let id = sampler.sample(&mut row, &generated).unwrap().0;
            assert_eq!(id, expected as u32);
            generated.push(id);
        }
        sampler.finish("stop").unwrap();
    }
}

#[test]
fn no_finite_candidate_and_premature_stop_are_errors_not_token_zero() {
    let tok = tokenizer(&["yes", "no", "eos"]);
    for temperature in [0.0, 0.7] {
        let (_, params) = bind(
            &ServerConfig::default(),
            &tok,
            json!({"hf2q_enable_thinking":false,"grammar":"root ::= \"yes\"","temperature":temperature}),
        );
        let mut sampler = Flash1017Sampler::new(&params, &[2]).unwrap();
        assert!(sampler
            .sample(&mut [f32::NEG_INFINITY, 10.0, 100.0], &[])
            .is_err());
        assert!(sampler.finish("stop").is_err());
    }
}

#[test]
fn count_penalties_act_on_generated_tokens_without_reviving_invalid_tokens() {
    let tok = tokenizer(&["a", "b", "c", "eos"]);
    for controls in [
        json!({"frequency_penalty":2.0}),
        json!({"presence_penalty":2.0}),
    ] {
        let mut wire = json!({"hf2q_enable_thinking":false,"grammar":"root ::= [ab] [ab]"});
        wire.as_object_mut()
            .unwrap()
            .extend(controls.as_object().unwrap().clone());
        let (_, params) = bind(&ServerConfig::default(), &tok, wire);
        let mut sampler = Flash1017Sampler::new(&params, &[3]).unwrap();
        assert_eq!(
            sampler.sample(&mut [2.0, 1.0, 100.0, 0.0], &[]).unwrap().0,
            0
        );
        assert_eq!(
            sampler.sample(&mut [2.0, 1.0, 100.0, 0.0], &[0]).unwrap().0,
            1
        );
        sampler.finish("stop").unwrap();
    }
}

#[test]
fn locked_schema_rejects_mutations_and_never_defers_to_thinking_or_auto() {
    let tok = tokenizer(&["{}", REFUSAL]);
    let (_, params) = bind(
        &locked(),
        &tok,
        json!({"tools":tools(),"tool_choice":"none"}),
    );
    assert!(!params.reasoning_forced_open);
    let runtime = engine::grammar_runtime_for_request(&params, REG)
        .unwrap()
        .unwrap();
    for invalid in [
        "{}",
        r#"{"decision":true}"#,
        r#"{"decision":"deny"}"#,
        r#"{"decision":"allow","extra":1}"#,
        REFUSAL,
    ] {
        let mut probe = runtime.clone();
        assert!(
            !probe.accept_bytes(invalid.as_bytes()) || !probe.is_terminally_accepted(),
            "{invalid}"
        );
    }
    let mut alias: ChatCompletionRequest = serde_json::from_value(body(
        json!({"model":"loaded-alias","tools":tools(),"beam_search":true}),
    ))
    .unwrap();
    let choice = validate_tool_request(&alias).unwrap();
    assert_eq!(
        compile_tool_grammar_for_request(&alias, &choice, REG, false)
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
    alias.extra.clear();
    assert!(
        compile_tool_grammar_for_request(&alias, &choice, REG, false)
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn unsupported_controls_are_400_before_model_lookup_or_sse() {
    use axum::{
        body::{to_bytes, Body},
        http::{header, Request},
    };
    use tower::ServiceExt;
    for stream in [false, true] {
        for (config, extra, field) in [
            (
                ServerConfig::default(),
                json!({"tools":tools(),"beam_search":true}),
                "beam_search",
            ),
            (
                ServerConfig::default(),
                json!({"response_format":{"type":"json_object"},"use_beam_search":true}),
                "use_beam_search",
            ),
            (
                locked(),
                json!({"unrecognized_sampler":true}),
                "unrecognized_sampler",
            ),
            (
                locked(),
                json!({"tools":tools(),"tool_choice":"required"}),
                "tool_choice",
            ),
            (locked(), json!({"grammar_lazy":false}), "grammar_lazy"),
        ] {
            let state = AppState::new(config);
            state.mark_not_ready();
            let mut request = body(extra);
            request["stream"] = json!(stream);
            let response = crate::serve::api::build_router(state)
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{request}");
            let error: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap())
                    .unwrap();
            assert_eq!(error["error"]["param"], field);
        }
    }
}
