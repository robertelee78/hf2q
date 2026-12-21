//! Real request compiler + token-acceptance regression; no model or HTTP.
use super::*;
use crate::serve::api::engine::{
    accept_grammar_token, grammar_runtime_for_request, GrammarKind, SamplingParams, ToolCallPolicy,
};
use crate::serve::api::schema::{ChatCompletionRequest, ToolChoiceValue};
use std::sync::Arc;

fn request() -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model":"DeepSeek V4 Flash 0731", "messages":[{"role":"user","content":"fix ports"}],
        "tool_choice":"auto", "parallel_tool_calls":false, "temperature":0,
        "reasoning_effort":"max", "max_completion_tokens":8192,
        "tools":[
            {"type":"function","function":{"name":"read_file","strict":false,
                "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
            {"type":"function","function":{"name":"write_file","strict":false,
                "parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
            {"type":"function","function":{"name":"run_tests","strict":false,
                "parameters":{"type":"object","properties":{"target":{"type":"string","enum":["ports","all"]}},"required":["target"]}}}
        ]
    })).unwrap()
}

fn invoke(path: &str) -> String {
    format!("<｜DSML｜invoke name=\"read_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">{path}</｜DSML｜parameter>\n</｜DSML｜invoke>")
}

#[test]
fn deepseek_auto_nonparallel_compiled_grammar_rejects_two_parsed_invokes() {
    let registration = registry::find_for("DeepSeek-V4-Flash-0731").unwrap();
    let req = request();
    assert!(!effective_parallel_tool_calls(
        &req,
        &ToolChoiceValue::Auto,
        Some(&registration)
    ));
    let grammar =
        compile_tool_grammar_for_request(&req, &ToolChoiceValue::Auto, Some(&registration), false)
            .expect("actual request compiler")
            .expect("native auto tool grammar");
    for count in [1, 2] {
        let body = if count == 1 {
            invoke("src/ports.rs")
        } else {
            format!("{}\n{}", invoke("src/ports.rs"), invoke("tests/ports.rs"))
        };
        assert_eq!(
            registry::parse_tool_call_bodies(&registration, &body)
                .unwrap()
                .len(),
            count
        );
        // Token fragments exercise the actual lazy marker scanner, including a
        // split marker and body suffix, rather than manually waking the runtime.
        let table = Arc::new(vec![
            b"reasoning preamble<".to_vec(),
            "｜DSML｜tool_calls>\n".as_bytes().to_vec(),
            format!("{body}\n</｜DSML｜tool_calls>").into_bytes(),
        ]);
        let params = SamplingParams {
            grammar: Some(grammar.clone()),
            token_bytes: Some(Arc::clone(&table)),
            grammar_kind: GrammarKind::ToolCallBodyAuto,
            tool_call_policy: ToolCallPolicy::AutoLazyGrammar,
            parallel_tool_calls: false,
            ..Default::default()
        };
        let mut runtime = grammar_runtime_for_request(&params, Some(&registration)).unwrap();
        assert!(runtime.as_ref().unwrap().is_awaiting_trigger());
        accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], 0).unwrap();
        accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], 1).unwrap();
        assert!(
            !runtime.as_ref().unwrap().is_awaiting_trigger(),
            "actual token path already activates unary"
        );
        let result = accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], 2);
        if count == 1 {
            result.expect("one real parsed call must remain valid");
            assert!(runtime.as_ref().unwrap().is_accepted());
        } else {
            assert!(
                result.is_err(),
                "nonparallel grammar must not swallow protocol boundaries as raw argument text"
            );
        }
    }
}

fn compiled_accepts(schema: serde_json::Value, value: &str, parallel: bool) -> bool {
    compiled_accepts_wire(schema, value, parallel, true)
}

fn compiled_accepts_wire(
    schema: serde_json::Value,
    value: &str,
    parallel: bool,
    is_string: bool,
) -> bool {
    let registration = registry::find_for("DeepSeek-V4-Flash-0731").unwrap();
    let mut req = request();
    req.parallel_tool_calls = Some(parallel);
    req.tools.as_mut().unwrap()[0]
        .function
        .parameters
        .as_mut()
        .unwrap()["properties"]["path"] = schema;
    let grammar =
        compile_tool_grammar_for_request(&req, &ToolChoiceValue::Auto, Some(&registration), false)
            .expect("supported delimiter-safe schema")
            .unwrap();
    let call = if is_string {
        invoke(value)
    } else {
        invoke(value).replace("string=\"true\"", "string=\"false\"")
    };
    let body = format!("{call}\n</｜DSML｜tool_calls>");
    let table = Arc::new(vec![
        "<｜DSML｜tool_calls>\n".as_bytes().to_vec(),
        body.into_bytes(),
    ]);
    let params = SamplingParams {
        grammar: Some(grammar),
        token_bytes: Some(Arc::clone(&table)),
        grammar_kind: GrammarKind::ToolCallBodyAuto,
        tool_call_policy: ToolCallPolicy::AutoLazyGrammar,
        parallel_tool_calls: parallel,
        ..Default::default()
    };
    let mut runtime = grammar_runtime_for_request(&params, Some(&registration)).unwrap();
    accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], 0).unwrap();
    accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], 1).is_ok()
        && runtime.as_ref().unwrap().is_accepted()
}

#[test]
fn deepseek_raw_strings_preserve_code_and_reject_exact_reserved_delimiter() {
    for code in [
        "fmt::Formatter<'_>",
        "Vec::<T>",
        "a < b && b > c",
        "line one\nline two",
        r"C:\tmp\file",
        "</｜DSML｜paramete",
        "<<</x>",
    ] {
        assert!(
            compiled_accepts(serde_json::json!({"type":"string"}), code, false),
            "{code:?}"
        );
    }
    for code in [
        "</｜DSML｜parameter>",
        r"\</｜DSML｜parameter>",
        "before </｜DSML｜parameter> after",
    ] {
        assert!(
            !compiled_accepts(serde_json::json!({"type":"string"}), code, false),
            "{code:?}"
        );
    }
}

#[test]
fn deepseek_raw_length_counter_preserves_unicode_bounds_and_delimiter_exclusion() {
    let schema = serde_json::json!({"type":"string","minLength":2,"maxLength":4});
    for code in ["<>", "é<>", r"\x", "abcd"] {
        assert!(compiled_accepts(schema.clone(), code, false), "{code:?}");
    }
    for code in ["a", "abcde", r"\"] {
        assert!(!compiled_accepts(schema.clone(), code, false), "{code:?}");
    }
    assert!(!compiled_accepts(
        serde_json::json!({"type":"string","maxLength":24}),
        "</｜DSML｜parameter>",
        false
    ));
}

#[test]
fn deepseek_safe_enum_const_literals_and_parallel_calls_remain_supported() {
    assert!(compiled_accepts(
        serde_json::json!({"type":"string","enum":["fmt::Formatter<'_>"]}),
        "fmt::Formatter<'_>",
        false
    ));
    assert!(compiled_accepts(
        serde_json::json!({"const":"Vec::<T>"}),
        "Vec::<T>",
        false
    ));
    let registration = registry::find_for("DeepSeek-V4-Flash-0731").unwrap();
    let mut req = request();
    req.parallel_tool_calls = Some(true);
    let grammar =
        compile_tool_grammar_for_request(&req, &ToolChoiceValue::Auto, Some(&registration), false)
            .unwrap()
            .unwrap();
    let body = format!(
        "{}\n{}\n</｜DSML｜tool_calls>",
        invoke("src/ports.rs"),
        invoke("tests/ports.rs")
    );
    let table = Arc::new(vec![
        "<｜DSML｜tool_calls>\n".as_bytes().to_vec(),
        body.into_bytes(),
    ]);
    let params = SamplingParams {
        grammar: Some(grammar),
        token_bytes: Some(Arc::clone(&table)),
        grammar_kind: GrammarKind::ToolCallBodyAuto,
        tool_call_policy: ToolCallPolicy::AutoLazyGrammar,
        parallel_tool_calls: true,
        ..Default::default()
    };
    let mut runtime = grammar_runtime_for_request(&params, Some(&registration)).unwrap();
    for token in 0..2 {
        accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], token).unwrap();
    }
    assert!(runtime.as_ref().unwrap().is_accepted());
}

#[test]
fn deepseek_unsafe_literals_uncomposed_patterns_and_resources_fail_closed() {
    let registration = registry::find_for("DeepSeek-V4-Flash-0731").unwrap();
    for schema in [
        serde_json::json!({"enum":["</｜DSML｜parameter>"]}),
        serde_json::json!({"const":"</｜DSML｜parameter>"}),
        serde_json::json!({"const":{"x":"</｜DSML｜parameter>"}}),
        serde_json::json!({"type":"string","pattern":".*"}),
        serde_json::json!({"type":"string","format":"not-a-known-format"}),
        serde_json::json!({"type":"string","maxLength":u64::MAX}),
    ] {
        let mut req = request();
        req.tools.as_mut().unwrap()[0]
            .function
            .parameters
            .as_mut()
            .unwrap()["properties"]["path"] = schema.clone();
        assert!(
            compile_tool_grammar_for_request(
                &req,
                &ToolChoiceValue::Auto,
                Some(&registration),
                false
            )
            .is_err(),
            "{schema}"
        );
    }
}

#[test]
fn deepseek_nested_json_strings_keys_and_unicode_bounds_remain_delimiter_safe() {
    let schema = serde_json::json!({"type":"object","properties":{
        "content":{"type":"string"}, "items":{"type":"array","items":{"type":"string"}}
    },"required":["content","items"],"additionalProperties":false});
    assert!(compiled_accepts_wire(
        schema.clone(),
        r#"{"content":"fmt::Formatter<'_>","items":["Vec::<T>"]}"#,
        false,
        false
    ));
    assert!(!compiled_accepts_wire(
        schema,
        r#"{"content":"</｜DSML｜parameter>","items":[]}"#,
        false,
        false
    ));
    for schema in [
        serde_json::json!({}),
        serde_json::json!(true),
        serde_json::json!({"type":"object"}),
    ] {
        assert!(compiled_accepts_wire(
            schema.clone(),
            r#"{"x":"Vec::<T>"}"#,
            false,
            false
        ));
        assert!(!compiled_accepts_wire(
            schema,
            r#"{"</｜DSML｜parameter>":"x"}"#,
            false,
            false
        ));
    }
    let open = serde_json::json!({"type":"object","properties":{"known":{"type":"string"}}});
    assert!(compiled_accepts_wire(
        open.clone(),
        r#"{"known":"fmt::<T>","other":"<"}"#,
        false,
        false
    ));
    assert!(compiled_accepts_wire(
        open.clone(),
        r#"{"\u003ckey":"value"}"#,
        false,
        false
    ));
    assert!(!compiled_accepts_wire(
        open,
        r#"{"bad</｜DSML｜parameter>":"x"}"#,
        false,
        false
    ));
    let bounded =
        serde_json::json!({"type":"array","items":{"type":"string","minLength":2,"maxLength":4}});
    assert!(compiled_accepts_wire(
        bounded.clone(),
        r#"["é<>","\u003c>"]"#,
        false,
        false
    ));
    assert!(!compiled_accepts_wire(
        bounded,
        r#"["abcde"]"#,
        false,
        false
    ));
}

#[test]
fn deepseek_safe_compiled_pattern_and_format_alphabets_preserve_constraints() {
    let identifier = serde_json::json!({"type":"string","pattern":"^[a-z][a-z0-9-]*$"});
    assert!(compiled_accepts(identifier.clone(), "port-name", false));
    assert!(!compiled_accepts(identifier, "Port_Name", false));
    let date = serde_json::json!({"type":"string","format":"date"});
    assert!(compiled_accepts(date.clone(), "2026-10-26", false));
    assert!(!compiled_accepts(date, "2026-19-26", false));
    assert!(compiled_accepts_wire(
        serde_json::json!({"type":"array","items":{
        "type":"string","pattern":"^CWE-[0-9]+$"}}),
        r#"["CWE-79"]"#,
        false,
        false
    ));
}

#[test]
fn deepseek_bounded_data_guard_survives_actual_three_tool_combiner() {
    for n in [4096, 65_536] {
        let schema=serde_json::json!({"type":"string","minLength":n,"maxLength":n});
        assert!(compiled_accepts_wire(schema.clone(),&"a".repeat(n),false,true));
        assert!(!compiled_accepts_wire(schema.clone(),&"a".repeat(n-1),false,true));
        assert!(!compiled_accepts_wire(schema,&"a".repeat(n+1),false,true));
    }
    let pair=serde_json::json!({"type":"string","minLength":2,"maxLength":2});
    assert!(compiled_accepts_wire(pair.clone(),r"\x",false,true));
    assert!(compiled_accepts_wire(pair,"😀é",false,true));
    assert!(!compiled_accepts_wire(serde_json::json!({"type":"string","maxLength":1}),r"\x",false,true));
    assert!(!compiled_accepts_wire(serde_json::json!({"type":"string","maxLength":64}),
        "x</｜DSML｜parameter>y",false,true));
}

#[test]
fn deepseek_literal_trailing_backslash_survives_other_raw_tool_and_union() {
    // The real three-tool request always includes generic raw write_file
    // content. A literal branch must not inherit that other branch's escape
    // completion constraint. PR402's literal emitter allowed these values.
    let value="x\\";
    for schema in [
        serde_json::json!({"type":"string","const":value}),
        serde_json::json!({"type":"string","enum":[value]}),
        serde_json::json!({"anyOf":[{"type":"string","const":value},{"type":"string","maxLength":8}]}),
    ] {
        assert!(compiled_accepts_wire(schema,value,false,true),
            "literal escape ending must not inherit another raw branch's end guard");
    }
}

#[test]
fn deepseek_variant_grammar_and_unary_extraction_agree_on_parallel_calls() {
    let compact = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"run_tests\">\n<｜DSML｜parameter name=\"target\" string=\"true\">all</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let spaced = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"run_tests\">\n<｜DSML｜ parameter name=\"target\" string=\"true\">all</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for (model, wire, foreign) in [
        ("DeepSeek-V4-Flash-0731", compact, spaced),
        ("DeepSeek-V4.1-Flash-1017", spaced, compact),
    ] {
        let registration = registry::find_for(model).unwrap();
        let reg = Some(&registration);
        let mut req = request();
        req.model = model.into();
        req.parallel_tool_calls = Some(true);
        let extracted = extract_tool_calls_from_text(wire, reg, ToolCallPolicy::Constrained);
        assert!(extracted.content.is_empty() && extracted.constrained_parse_failure.is_none());
        assert_eq!(extracted.tool_calls.len(), 2);
        for (call, (name, args)) in extracted.tool_calls.iter().zip([
            ("read_file", serde_json::json!({"path":"src/lib.rs"})),
            ("run_tests", serde_json::json!({"target":"all"})),
        ]) {
            assert_eq!(call.function.name, name);
            assert_eq!(serde_json::from_str::<serde_json::Value>(&call.function.arguments).unwrap(), args);
        }
        let foreign_body = &foreign[foreign.find('\n').unwrap()..=foreign.rfind('\n').unwrap()];
        assert!(registry::parse_tool_call_bodies(&registration, foreign_body).is_none());
        let eager = compile_tool_grammar_for_request(&req, &ToolChoiceValue::Required, reg, false)
            .unwrap().unwrap();
        let root = eager.rule_id("root").unwrap();
        let mut runtime = grammar::GrammarRuntime::new(eager, root).unwrap();
        assert!(!runtime.clone().accept_bytes(foreign.as_bytes()));
        assert!(runtime.accept_bytes(wire.as_bytes()) && runtime.is_accepted());

        let split = wire.find('>').unwrap() + 2;
        let table = Arc::new(vec![
            b"preface<".to_vec(), "｜DSML｜".as_bytes().to_vec(),
            wire["<｜DSML｜".len()..split].as_bytes().to_vec(),
            wire[split..].as_bytes().to_vec(),
        ]);
        for requested in [None, Some(true), Some(false)] {
            req.parallel_tool_calls = requested;
            let parallel = effective_parallel_tool_calls(&req, &ToolChoiceValue::Auto, reg);
            let grammar = compile_tool_grammar_for_request(&req, &ToolChoiceValue::Auto, reg, false)
                .unwrap().unwrap();
            let params = SamplingParams {
                grammar: Some(grammar), token_bytes: Some(Arc::clone(&table)),
                grammar_kind: GrammarKind::ToolCallBodyAuto,
                tool_call_policy: ToolCallPolicy::AutoLazyGrammar,
                parallel_tool_calls: parallel, ..Default::default()
            };
            let mut runtime = grammar_runtime_for_request(&params, reg).unwrap();
            for token in 0..3 {
                accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], token).unwrap();
                assert_eq!(runtime.as_ref().unwrap().is_awaiting_trigger(), token < 2);
            }
            let accepted = accept_grammar_token(&mut runtime, Some(table.as_slice()), &[], 3).is_ok()
                && runtime.as_ref().unwrap().is_accepted();
            assert_eq!(
                accepted,
                requested.unwrap_or(model == "DeepSeek-V4.1-Flash-1017"),
                "{model} {requested:?}"
            );
        }
    }
}

#[test]
fn deepseek_variant_prompt_uses_native_reasoning_and_tools_without_template_fallback() {
    use crate::serve::api::engine_deepseek4::Deepseek4LoadedModel;
    let req = request();
    for (arch, marker, foreign) in [
        ("deepseek4", "<｜DSML｜tool_calls>", "<｜DSML｜ calls>"),
        ("deepseek41", "<｜DSML｜ calls>", "<｜DSML｜tool_calls>"),
    ] {
        let registration = registry::find_for_architecture(arch).unwrap();
        let reg = Some(&registration);
        let template = Deepseek4LoadedModel::serving_chat_template(arch).unwrap();
        let supports = crate::serve::template_supports_enable_thinking(template);
        assert_eq!(reasoning_channel_for(reg, supports), ReasoningChannel::DeepSeekTier);
        assert!(deepseek_required_tool_thinking_eligible(reg, true, true, 1, false, false, None));
        let controls = reasoning_controls_from_request(&req, reg).unwrap();
        let kwargs = resolve_api_template_kwargs(reg, None, controls.effort);
        let expected = if arch == "deepseek41" { serde_json::json!(100) } else { serde_json::json!("max") };
        assert_eq!(kwargs.as_ref().unwrap()["reasoning_effort"], expected);
        let rendered = render_chat_prompt_or_400(
            template, &req.messages, req.tools.as_deref(), true, kwargs.as_ref(),
        ).unwrap();
        let loaded = render_chat_prompt_or_400(
            engine::ChatEncoding::for_model(reg, "{{ raise_exception('foreign Jinja') }}"),
            &req.messages, req.tools.as_deref(), true, kwargs.as_ref(),
        ).unwrap();
        assert_eq!(loaded, rendered);
        assert!(registry::prompt_seeds_reasoning_open(&rendered, &registration));
        assert!(rendered.contains(marker) && !rendered.contains(foreign), "{rendered}");
        if arch == "deepseek41" {
            assert!(supports);
            assert!(rendered.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 "));
        } else {
            assert!(!rendered.contains("<｜System｜>"));
        }
    }
}

#[tokio::test]
async fn deepseek41_effort_invalid_shapes_fail_before_model_resolution() {
    use crate::serve::api::state::{AppState, ServerConfig};
    use serde_json::json;

    let state = AppState::new(ServerConfig::default());
    for bad in [json!(true), json!(1.0), json!([]), json!({}), json!(-1), json!(0), json!(101)] {
        for field in [json!({"reasoning_effort": bad}), json!({"reasoning":{"effort":bad}})] {
            let mut body = json!({"model":"unknown","messages":[{"role":"user","content":"hi"}]});
            body.as_object_mut().unwrap().extend(field.as_object().unwrap().clone());
            let req = serde_json::from_value(body).unwrap();
            let response = prepare_chat_generation_core(&state, &req, None, |_, _| {
                panic!("malformed effort reached model resolution")
            })
            .await
            .err()
            .unwrap();
            assert_eq!(response.status().as_u16(), 400);
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(error["error"]["param"], "reasoning_effort");
        }
    }
}

#[test]
fn deepseek41_effort_developer_instructions_survive_both_overflow_policies() {
    let mut req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"alias", "messages":[{"role":"developer","content":"use only local files"},
            {"role":"user","content":"old"}, {"role":"user","content":"fix ports"}]
    })).unwrap();
    crate::serve::deepseek_encoding::normalize_v41_roles(
        req.messages.iter_mut().map(|message| &mut message.role),
    );
    let split = split_for_summarize(&req.messages, 1);
    assert_eq!(split.system_prefix, &req.messages[..1]);
    assert_eq!(split.summary_window, &req.messages[1..2]);
    let TruncateOutcome::Truncated(kept, _, _) =
        truncate_left(&req.messages, 3, |messages| Ok::<_, ()>(messages.len()))
    else {
        panic!("expected only the old user turn to be dropped");
    };
    assert_eq!(kept, [req.messages[0].clone(), req.messages[2].clone()]);
}

#[test]
fn deepseek41_efforts_drive_native_prompt_budget_and_request_limits() {
    use serde_json::json;
    let reg = Some(&registry::DEEPSEEK41);
    let encoding = engine::ChatEncoding::for_model(reg, "not a Jinja path");
    for (wire, native, ceiling, limit) in [
        (json!(null), 75, Some(8192), 65_536),
        (json!("none"), 0, None, 8_192),
        (json!("minimal"), 0, None, 8_192),
        (json!("low"), 50, Some(512), 65_536),
        (json!("medium"), 75, Some(2048), 65_536),
        (json!("high"), 75, Some(8192), 65_536),
        (json!("xhigh"), 100, None, 131_072),
        (json!("max"), 100, None, 131_072),
        (json!(1), 1, Some(512), 65_536),
        (json!("50"), 50, Some(512), 65_536),
        (json!(51), 51, Some(8192), 65_536),
        (json!("75"), 75, Some(8192), 65_536),
        (json!(76), 76, None, 65_536),
        (json!("100"), 100, None, 131_072),
    ] {
        let mut req: ChatCompletionRequest = serde_json::from_value(json!({
            "model":"loaded-alias", "messages":[{"role":"developer","content":"use tools"},
                {"role":"user","content":"fix ports"}], "reasoning":{"effort":wire}
        })).unwrap();
        req.tools = request().tools;
        let controls = reasoning_controls_from_request(&req, reg).unwrap();
        let thinking = controls.thinking_enabled_override().unwrap_or(true);
        assert_eq!(thinking, native != 0);
        assert_eq!(controls.sampling(&req, true, thinking), (limit, 1.0, 1.0));
        let kwargs = resolve_api_template_kwargs(reg, None, controls.effort);
        let prompt = render_chat_prompt_or_400(
            encoding, &req.messages, req.tools.as_deref(), thinking, kwargs.as_ref(),
        ).unwrap();
        assert_eq!(prompt.matches("<｜System｜>").count(), 1);
        assert!(prompt.contains("use tools") && prompt.contains("<｜DSML｜ calls>"));
        assert_eq!(prompt.contains("Reasoning Effort:"), thinking);
        if thinking {
            assert!(prompt.contains(&format!("Reasoning Effort: {native} ")), "{wire}");
        }
        let result = resolve_thinking_budget_policy(
            reg, ReasoningChannel::DeepSeekTier, &controls, thinking, &ToolChoiceValue::Auto,
            limit, qwen_tool_chain_state(&req.messages), None, Some(512), false, true,
            |_| Ok(Arc::new(vec![7])),
        ).unwrap();
        assert_eq!(result.thinking_budget, ceiling, "{wire}");
    }
}

#[test]
fn deepseek41_effort_omitted_uses_native_ceiling_only_for_open_thinking() {
    let resolve = |reg, thinking, choice, limit, client: Option<usize>, slot_aware| {
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "loaded-alias",
            "messages": [{"role": "user", "content": "fix ports"}],
            "max_tokens": limit,
            "thinking_token_budget": client
        })).unwrap();
        let controls = reasoning_controls_from_request(&req, reg).unwrap();
        resolve_thinking_budget_policy(
            reg, ReasoningChannel::DeepSeekTier, &controls, thinking, &choice,
            limit, qwen_tool_chain_state(&req.messages), None, Some(512), false, slot_aware,
            |_| Ok(Arc::new(vec![7])),
        )
    };
    let v41 = Some(&registry::DEEPSEEK41);
    let auto = ToolChoiceValue::Auto;
    let short = resolve(v41, true, auto.clone(), 2048, None, true).unwrap();
    assert_eq!(short.thinking_budget, Some(1536));
    assert_eq!(short.reasoning_close_tokens.as_deref().unwrap().as_slice(), &[7]);
    for (reg, thinking) in [(v41, false), (Some(&registry::DEEPSEEK4), true)] {
        let result = resolve(reg, thinking, auto.clone(), 2048, None, true).unwrap();
        assert_eq!(result.thinking_budget, None);
        assert_eq!(result.dropped_budget, None);
    }
    for choice in [ToolChoiceValue::Required, ToolChoiceValue::Function("read_file".into())] {
        let tool = resolve(v41, true, choice, 2048, None, true).unwrap();
        assert_eq!(tool.thinking_budget, Some(512));
        assert!(tool.deepseek_required_tool_mode);
    }
    for (client, expected) in [(300, 300), (10_000, 8192)] {
        let result = resolve(v41, true, auto.clone(), 16_384, Some(client), true).unwrap();
        assert_eq!(result.thinking_budget, Some(expected));
    }
    assert!(resolve(v41, true, auto.clone(), 2048, Some(2048), true).is_err());
    assert!(resolve(v41, true, auto.clone(), 2048, Some(300), false).is_err());
    for (limit, slot_aware) in [(2048, false), (2, true)] {
        let result = resolve(v41, true, auto.clone(), limit, None, slot_aware).unwrap();
        assert_eq!(result.thinking_budget, None);
        assert_eq!(result.dropped_budget.unwrap().0, 8192);
    }
}

#[test]
fn deepseek41_effort_errors_aliases_and_constrained_tool_budgets() {
    use serde_json::json;
    let reg = Some(&registry::DEEPSEEK41);
    for bad in [json!(0), json!(101), json!(-1), json!(true), json!(75.0), json!("1.0"),
                json!("+1"), json!("00"), json!("101"), json!("unknown")] {
        for field in [json!({"reasoning_effort": bad}), json!({"reasoning":{"effort":bad}})] {
            let mut wire = json!({"model":"alias","messages":[]});
            wire.as_object_mut().unwrap().extend(field.as_object().unwrap().clone());
            let req = serde_json::from_value(wire).unwrap();
            assert_eq!(reasoning_controls_from_request(&req, reg).unwrap_err().param, "reasoning_effort");
        }
    }
    for (effort, client, expected) in [(1, Some(1024), 512), (51, Some(300), 300),
                                      (76, None, 512), (100, Some(600), 600)] {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model":"alias", "messages":[], "reasoning_effort":effort,
            "reasoning":{"max_tokens":client,"effort":effort.to_string()},
            "temperature":0.0,"top_p":0.7,"max_tokens":8000,"max_completion_tokens":2048
        })).unwrap();
        assert!(reasoning_controls_from_request(&req, Some(&registry::DEEPSEEK4)).is_err());
        let controls = reasoning_controls_from_request(&req, reg).unwrap();
        assert_eq!(controls.sampling(&req, true, true), (2048, 0.0, 0.7));
        for choice in [ToolChoiceValue::Required, ToolChoiceValue::Function("read_file".into())] {
            let result = resolve_thinking_budget_policy(
                reg, ReasoningChannel::DeepSeekTier, &controls, true, &choice, 2048,
                qwen_tool_chain_state(&req.messages), None, Some(512), false, true,
                |_| Ok(Arc::new(vec![7])),
            ).unwrap();
            assert_eq!(result.thinking_budget, Some(expected));
            assert!(result.deepseek_required_tool_mode);
        }
    }
}


#[test]
fn deepseek41_refuses_wrong_engine_and_reserved_literals_before_generation() {
    let mut req = request();
    req.model = "DeepSeek-V4.1-Flash-1017".into();
    for output_constraint in [false, true] {
        let result = compile_tool_grammar_for_request(
            &req, &ToolChoiceValue::Auto, Some(&registry::DEEPSEEK4), output_constraint,
        );
        assert_eq!(result.err().unwrap().status().as_u16(), 400);
    }
    for schema in [
        serde_json::json!({"type":"string","const":"</｜DSML｜ parameter>"}),
        serde_json::json!({"enum":[{"x":"</｜DSML｜ parameter>"}]}),
        serde_json::json!({"type":"array","items":{"type":"string","enum":["</｜DSML｜ parameter>"]}}),
        serde_json::json!({"type":"object","properties":{"</｜DSML｜ parameter>":{"type":"string"}}}),
    ] {
        req.tools.as_mut().unwrap()[0].function.parameters.as_mut().unwrap()["properties"]["path"] = schema;
        let result = compile_tool_grammar_for_request(
            &req, &ToolChoiceValue::Required, Some(&registry::DEEPSEEK41), false,
        );
        assert_eq!(result.err().unwrap().status().as_u16(), 400);
    }
}

#[test]
fn deepseek_optional_only_arguments_match_native_empty_and_populated_forms() {
    for (model, outer, gap, empty) in [
        ("DeepSeek-V4-Flash-0731", "tool_calls", "", ""),
        ("DeepSeek-V4.1-Flash-1017", " calls", " ", "\n"),
    ] {
        let reg = registry::find_for(model).unwrap();
        let mut req = request();
        req.model = model.into();
        let tools = req.tools.as_mut().unwrap();
        tools.truncate(1);
        tools[0].function.parameters = Some(serde_json::json!({
            "type":"object", "properties":{"path":{"type":"string"}}
        }));
        let grammar = compile_tool_grammar_for_request(
            &req, &ToolChoiceValue::Required, Some(&reg), false,
        ).unwrap().unwrap();
        let root = grammar.rule_id("root").unwrap();
        let runtime = grammar::GrammarRuntime::new(grammar, root).unwrap();
        let wire = |args: &str| format!(
            "<｜DSML｜{outer}>\n<｜DSML｜{gap}invoke name=\"read_file\">\n{args}\
             </｜DSML｜{gap}invoke>\n</｜DSML｜{outer}>"
        );
        let path = format!("before</｜DSML｜{outer}>after");
        let parameter = format!(
            "<｜DSML｜{gap}parameter name=\"path\" string=\"true\">{path}</｜DSML｜{gap}parameter>\n"
        );
        for (args, expected) in [
            (empty, serde_json::json!({})),
            (parameter.as_str(), serde_json::json!({"path":path})),
        ] {
            let text = wire(args);
            let mut active = runtime.clone();
            assert!(active.accept_bytes(text.as_bytes()) && active.is_accepted(), "{text}");
            let output = extract_tool_calls_from_text(&text, Some(&reg), ToolCallPolicy::Constrained);
            assert!(output.content.is_empty() && output.constrained_parse_failure.is_none());
            assert_eq!(output.tool_calls.len(), 1);
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&output.tool_calls[0].function.arguments).unwrap(),
                expected,
            );
        }
        if !empty.is_empty() {
            let bare = wire("");
            assert!(!runtime.clone().accept_bytes(bare.as_bytes()));
            let output = extract_tool_calls_from_text(&bare, Some(&reg), ToolCallPolicy::Constrained);
            assert!(output.constrained_parse_failure.is_some());
        }
    }
}

#[test]
fn deepseek41_rejects_unrepresentable_parameter_names_before_generation() {
    let mut req = request();
    req.tools.as_mut().unwrap()[0].function.parameters = Some(serde_json::json!({
        "type":"object", "properties":{"a\"b":{"type":"string"}}, "required":["a\"b"]
    }));
    for choice in [ToolChoiceValue::Auto, ToolChoiceValue::Required] {
        req.model = "DeepSeek-V4.1-Flash-1017".into();
        let result = compile_tool_grammar_for_request(&req, &choice, Some(&registry::DEEPSEEK41), false);
        assert_eq!(result.err().unwrap().status().as_u16(), 400);
        req.model = "DeepSeek-V4-Flash-0731".into();
        let grammar = compile_tool_grammar_for_request(&req, &choice, Some(&registry::DEEPSEEK4), false)
            .unwrap().unwrap();
        let root = grammar.rule_id("root").unwrap();
        let mut runtime = grammar::GrammarRuntime::new(grammar, root).unwrap();
        let wire = format!("<｜DSML｜tool_calls>\n{}\n</｜DSML｜tool_calls>", invoke("source").replace("path", "a\"b"));
        let body = match choice {
            ToolChoiceValue::Auto => wire.strip_prefix("<｜DSML｜tool_calls>").unwrap(),
            _ => wire.as_str(),
        };
        assert!(runtime.accept_bytes(body.as_bytes()) && runtime.is_accepted());
        let output = extract_tool_calls_from_text(&wire, Some(&registry::DEEPSEEK4), ToolCallPolicy::Constrained);
        assert_eq!(output.tool_calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&output.tool_calls[0].function.arguments).unwrap(),
            serde_json::json!({"a\"b":"source"}),
        );
    }
}
