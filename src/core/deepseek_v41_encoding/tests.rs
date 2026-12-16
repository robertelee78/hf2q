//! Flash-1214 `encoding/test_encoding.py` rendering and parsing cases plus
//! consumer regressions. Token ID and control span cases live in `tokenizer`.
use super::*;

const TOOL: &str = r#"{"type":"function","function":{"name":"lookup","description":"Look up a value","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}}}}}"#;
const TOOL_CALL_MESSAGES: &str = r#"[{"role":"user","content":"question"},{"role":"assistant","reasoning_content":"  reason  ","content":"summary","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{\"query\":\"value\",\"limit\":2}"}}]}]"#;
const TOOL_OUTPUT: &str = "  reason  </think>summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
const EXAMPLES: &str =
    include_str!("../../../tests/fixtures/deepseek_v41_encoding/example_harmony.json");
const EXAMPLE_TEXT: &str =
    include_str!("../../../tests/fixtures/deepseek_v41_encoding/example.txt");
fn value(json: &str) -> OrderedValue {
    serde_json::from_str(json).unwrap()
}
fn messages(json: &str) -> Vec<Message> {
    messages_from_json(json).unwrap()
}
fn options(mode: ThinkingMode) -> EncodeOptions {
    EncodeOptions::new(mode)
}
fn chat(messages: &[Message]) -> String {
    encode_messages(messages, options(ThinkingMode::Chat))
        .unwrap()
        .into_text()
}
fn thinking(messages: &[Message]) -> String {
    encode_messages(messages, options(ThinkingMode::Thinking))
        .unwrap()
        .into_text()
}
fn tool() -> ToolDefinition {
    serde_json::from_str(TOOL).unwrap()
}
fn budget(value: u8) -> String {
    format!("{SYSTEM}Reasoning Effort: {value} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
}

#[test]
fn v41_renders_images() {
    let history = messages(
        r#"[{"role":"user","content":[{"type":"text","text":"inspect"},{"type":"image_url","image_url":{"url":"/unused/image.png"}}]}]"#,
    );
    let encoded = encode_messages_with_context(&history, &[], options(ThinkingMode::Chat)).unwrap();
    assert_eq!(
        encoded.as_str(),
        format!("{BOS}{USER}inspect\n\n{IMAGE_PLACEHOLDER}{ASSISTANT}{THINK_END}")
    );
    assert_eq!(
        encoded.images,
        vec![value(r#"{"type":"image","url":"/unused/image.png"}"#)]
    );
}

#[test]
fn v41_rejects_image_placeholder_in_text_both_roles() {
    for role in ["user", "tool"] {
        let message = Message::new(role, format!("hi {IMAGE_PLACEHOLDER}"));
        assert!(
            encode_messages(&[message], options(ThinkingMode::Chat)).is_err(),
            "{role}"
        );
    }
}

#[test]
fn v41_tool_result_images_follow_prompt_order_all_four_input_formats() {
    for input_format in [
        "content_blocks",
        "tool_messages",
        "tool_content_blocks",
        "context",
    ] {
        let history = messages(
            r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"history.png"}}]},{"role":"assistant","tool_calls":[{"id":"a","function":{"name":"a","arguments":"{}"}},{"id":"b","function":{"name":"b","arguments":"{}"}}]}]"#,
        );
        let results = value(
            r#"[{"type":"tool_result","tool_use_id":"b","content":[{"type":"text","text":"result b"},{"type":"image_url","image_url":{"url":"b.png"}}]},{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"result a"},{"type":"image_url","image_url":{"url":"a.png"}}]}]"#,
        );
        let OrderedValue::Array(results) = results else {
            unreachable!()
        };
        let mut current = Vec::new();
        if input_format != "context" {
            current.extend(history.clone());
        }
        if matches!(input_format, "tool_messages" | "tool_content_blocks") {
            for block in &results {
                let mut message = Message::new("tool", "");
                message.tool_call_id = Some(block.field("tool_use_id").into());
                let content = block.get("content").unwrap().clone();
                if input_format == "tool_messages" {
                    message.content = Some(content);
                } else {
                    message.content = None;
                    let OrderedValue::Array(blocks) = content else {
                        unreachable!()
                    };
                    message.content_blocks = Some(blocks);
                }
                current.push(message);
            }
        } else {
            let mut user = Message::new("user", "");
            user.content_blocks = Some(results);
            current.push(user);
        }
        let context = if input_format == "context" {
            history
        } else {
            Vec::new()
        };
        let original = (current.clone(), context.clone());
        let encoded =
            encode_messages_with_context(&current, &context, options(ThinkingMode::Chat)).unwrap();
        assert!(encoded.as_str().ends_with(&format!("{USER}<tool_result>result a\n\n{IMAGE_PLACEHOLDER}</tool_result>\n\n<tool_result>result b\n\n{IMAGE_PLACEHOLDER}</tool_result>{ASSISTANT}{THINK_END}")), "{input_format}");
        let urls: Vec<_> = encoded
            .images
            .iter()
            .map(|image| image.field("url"))
            .collect();
        assert_eq!(
            urls,
            if context.is_empty() {
                vec!["history.png", "a.png", "b.png"]
            } else {
                vec!["a.png", "b.png"]
            },
            "{input_format}"
        );
        assert_eq!(
            (current, context),
            original,
            "input mutation for {input_format}"
        );
    }
}

#[test]
fn v41_maps_all_seven_reference_efforts() {
    for (effort, expected) in [
        ("null", 75),
        ("\"low\"", 50),
        ("\"high\"", 75),
        ("\"max\"", 100),
        ("1", 1),
        ("42", 42),
        ("100", 100),
    ] {
        let mut opts = options(ThinkingMode::Thinking);
        opts.reasoning_effort = ReasoningEffort::try_from(&value(effort)).unwrap();
        let prompt = encode_messages(&[Message::new("user", "question")], opts).unwrap();
        assert_eq!(
            prompt.as_str(),
            format!(
                "{BOS}{}{USER}question{ASSISTANT}{THINK_START}",
                budget(expected)
            ),
            "{effort}"
        );
    }
}

#[test]
fn v41_only_adds_reasoning_effort_to_first_thinking_message() {
    let history = [
        Message::new("system", "system"),
        Message::new("user", "question"),
    ];
    let mut opts = options(ThinkingMode::Thinking);
    opts.reasoning_effort = ReasoningEffort::new(100).unwrap();
    assert_eq!(
        render_message(1, &history, opts).unwrap(),
        format!("{USER}question{ASSISTANT}{THINK_START}")
    );
    assert_eq!(
        render_message(0, &history, options(ThinkingMode::Chat)).unwrap(),
        format!("{SYSTEM}system")
    );
}

#[test]
fn v41_chat_mode_has_no_reasoning_effort_or_system_token() {
    let mut opts = options(ThinkingMode::Chat);
    opts.reasoning_effort = ReasoningEffort::new(100).unwrap();
    assert_eq!(
        encode_messages(&[Message::new("user", "hello")], opts)
            .unwrap()
            .as_str(),
        format!("{BOS}{USER}hello{ASSISTANT}{THINK_END}")
    );
}

#[test]
fn v41_rejects_out_of_range_or_unknown_efforts() {
    for effort in ["-1", "0", "101", "\"medium\"", "\"xhigh\""] {
        assert!(
            ReasoningEffort::try_from(&value(effort)).is_err(),
            "{effort}"
        );
    }
}
#[test]
fn v41_rejects_all_three_non_string_non_integer_efforts() {
    for effort in ["true", "false", "1.5"] {
        assert!(
            ReasoningEffort::try_from(&value(effort)).is_err(),
            "{effort}"
        );
    }
}

#[test]
fn v41_leading_system_message_uses_system_token() {
    assert_eq!(
        chat(&[
            Message::new("system", "You are a helpful assistant."),
            Message::new("user", "hello")
        ]),
        format!("{BOS}{SYSTEM}You are a helpful assistant.{USER}hello{ASSISTANT}{THINK_END}")
    );
}
#[test]
fn v41_mid_conversation_system_message() {
    let history = messages(
        r#"[{"role":"system","content":"sys"},{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"system","content":"mid sys"}]"#,
    );
    let mut opts = options(ThinkingMode::Thinking);
    opts.reasoning_effort = ReasoningEffort::new(88).unwrap();
    assert_eq!(
        encode_messages(&history, opts).unwrap().as_str(),
        format!(
            "{BOS}{}sys{USER}q1{ASSISTANT}{THINK_END}a1{EOS}{SYSTEM}mid sys{ASSISTANT}{THINK_START}",
            budget(88)
        )
    );
}

#[test]
fn v41_tool_instructions_use_spaced_dsml_tags_in_chat_mode() {
    let mut system = Message::new("system", "system");
    system.tools.push(tool());
    let prompt = chat(&[system, Message::new("user", "question")]);
    assert!(prompt.starts_with(&format!("{BOS}{SYSTEM}system\n\n## Tools\n\n")));
    assert!(prompt.contains("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>"));
    for unspaced in [
        "<｜DSML｜tool_calls>",
        "<｜DSML｜invoke",
        "<｜DSML｜parameter",
    ] {
        assert!(!prompt.contains(unspaced));
    }
}
#[test]
fn v41_renders_spaced_dsml_with_assistant_semantics() {
    assert_eq!(
        render_message(
            1,
            &messages(TOOL_CALL_MESSAGES),
            options(ThinkingMode::Thinking)
        )
        .unwrap(),
        TOOL_OUTPUT
    );
}
#[test]
fn v41_parses_spaced_dsml_roundtrip() {
    let parsed = parse_completion(TOOL_OUTPUT, ThinkingMode::Thinking).unwrap();
    assert_eq!(parsed.role, "assistant");
    assert_eq!(parsed.reasoning_content, "  reason  ");
    assert_eq!(parsed.content, "summary");
    assert_eq!(parsed.tool_calls[0].function.name, "lookup");
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        r#"{"query": "value", "limit": 2}"#
    );
    let context = [Message::new("user", "question")];
    assert_eq!(
        encode_messages_with_context(
            &[parsed.into_message()],
            &context,
            options(ThinkingMode::Thinking)
        )
        .unwrap()
        .as_str(),
        TOOL_OUTPUT
    );
}
#[test]
fn v41_parse_rejects_unspaced_v4_dsml() {
    let old = TOOL_OUTPUT
        .replace("｜DSML｜ calls", "｜DSML｜tool_calls")
        .replace("｜DSML｜ invoke", "｜DSML｜invoke")
        .replace("｜DSML｜ parameter", "｜DSML｜parameter");
    assert!(parse_completion(&old, ThinkingMode::Thinking).is_err());
}

#[test]
fn v41_renders_namespaced_tool_schemas_all_four_forms() {
    for location in ["tool", "function"] {
        for namespace in [
            value("\"search\""),
            value(r#"{"name":"search","description":"Search tools."}"#),
        ] {
            let mut definition = tool();
            if location == "tool" {
                definition.namespace = Some(namespace.clone());
            } else {
                definition.function.set("namespace", namespace.clone());
            }
            let original = definition.clone();
            let mut system = Message::new("system", "system");
            system.tools.push(definition.clone());
            let prompt = chat(&[system]);
            let mut schema = tool().function;
            schema.set("name", OrderedValue::String("search::lookup".into()));
            if matches!(namespace, OrderedValue::Object(_)) {
                schema.set(
                    "description",
                    OrderedValue::String("Search tools.\nLook up a value".into()),
                );
            }
            assert!(
                prompt.contains(&schema.python_json()),
                "{location}: {namespace:?}"
            );
            assert!(!prompt.contains("\"namespace\":"));
            assert_eq!(definition, original);
        }
    }
}
#[test]
fn v41_namespaced_tool_calls_roundtrip_all_six_forms() {
    for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
        for location in ["tool", "function", "qualified_name"] {
            let mut history = messages(TOOL_CALL_MESSAGES);
            let call = &mut history[1].tool_calls[0];
            match location {
                "tool" => call.namespace = Some("search".into()),
                "function" => call.function.namespace = Some("search".into()),
                _ => call.function.name = "search::lookup".into(),
            }
            let original = history.clone();
            let expected = TOOL_OUTPUT.replace("name=\"lookup\"", "name=\"search::lookup\"");
            let expected = if mode == ThinkingMode::Chat {
                expected.split_once(THINK_END).unwrap().1
            } else {
                &expected
            };
            assert_eq!(
                render_message(1, &history, options(mode.clone())).unwrap(),
                expected
            );
            let parsed = parse_completion(expected, mode.clone()).unwrap();
            assert_eq!(
                parsed.tool_calls,
                vec![ParsedToolCall {
                    call_type: "function".into(),
                    namespace: Some("search".into()),
                    function: ParsedToolCallFunction {
                        name: "lookup".into(),
                        arguments: r#"{"query": "value", "limit": 2}"#.into()
                    }
                }]
            );
            assert_eq!(
                encode_messages_with_context(
                    &[parsed.into_message()],
                    &history[..1],
                    options(mode.clone())
                )
                .unwrap()
                .as_str(),
                expected
            );
            assert_eq!(history, original);
        }
    }
}
#[test]
fn v41_keeps_same_named_tools_in_separate_namespaces() {
    let mut system = Message::new("system", "system");
    let mut assistant = Message::new("assistant", "summary");
    for namespace in [None, Some("search"), Some("files")] {
        let mut definition = tool();
        definition.namespace = namespace.map(|n| value(&format!(r#"{{"name":"{n}"}}"#)));
        system.tools.push(definition);
        let mut call = messages(TOOL_CALL_MESSAGES).remove(1).tool_calls.remove(0);
        call.namespace = namespace.map(str::to_owned);
        assistant.tool_calls.push(call);
    }
    let history = [system, Message::new("user", "question"), assistant];
    let prompt = chat(&history);
    for name in ["lookup", "search::lookup", "files::lookup"] {
        assert!(prompt.contains(&format!("\"name\": \"{name}\"")));
        assert!(prompt.contains(&format!("<｜DSML｜ invoke name=\"{name}\">")));
    }
    let parsed = parse_completion(
        &render_message(2, &history, options(ThinkingMode::Chat)).unwrap(),
        ThinkingMode::Chat,
    )
    .unwrap();
    assert_eq!(
        parsed
            .tool_calls
            .iter()
            .map(|c| c.namespace.as_deref())
            .collect::<Vec<_>>(),
        [None, Some("search"), Some("files")]
    );
    assert!(parsed
        .tool_calls
        .iter()
        .all(|c| c.function.name == "lookup"));
}
#[test]
fn v41_does_not_duplicate_a_qualified_namespace() {
    let mut definition = tool();
    definition
        .function
        .set("name", OrderedValue::String("search::lookup".into()));
    definition.namespace = Some(value(r#"{"name":"search","description":"Search tools."}"#));
    let schemas = tools_from_openai_format(&[definition]).unwrap();
    assert_eq!(schemas[0].field("name"), "search::lookup");
    assert_eq!(
        schemas[0].field("description"),
        "Search tools.\nLook up a value"
    );
    let mut history = messages(TOOL_CALL_MESSAGES);
    history[1].tool_calls[0].function.name = "search::lookup".into();
    history[1].tool_calls[0].namespace = Some("search".into());
    assert_eq!(
        render_message(1, &history, options(ThinkingMode::Thinking)).unwrap(),
        TOOL_OUTPUT.replace("name=\"lookup\"", "name=\"search::lookup\"")
    );
}
#[test]
fn v41_rejects_all_three_ambiguous_namespaces() {
    for (name, namespace) in [
        ("search::lookup", Some("files")),
        ("search::nested::lookup", None),
        ("lookup", Some("search::nested")),
    ] {
        let mut definition = tool();
        definition
            .function
            .set("name", OrderedValue::String(name.into()));
        definition.namespace = namespace.map(|n| OrderedValue::String(n.into()));
        assert!(tools_from_openai_format(&[definition]).is_err());
        let mut history = messages(TOOL_CALL_MESSAGES);
        history[1].tool_calls[0].function.name = name.into();
        history[1].tool_calls[0].namespace = namespace.map(str::to_owned);
        assert!(render_message(1, &history, options(ThinkingMode::Thinking)).is_err());
    }
}

#[test]
fn v41_drop_thinking_without_tools_preserves_current_tool_turn() {
    let mut history = messages(
        r#"[{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"},{"role":"assistant","reasoning_content":"r2","tool_calls":[{"id":"c1","function":{"name":"lookup","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"value"}]"#,
    );
    let prompt = thinking(&history);
    assert!(prompt.contains(&format!("{USER}q1{ASSISTANT}{THINK_END}a1{EOS}")));
    assert!(!prompt.contains("r1"));
    assert!(prompt.contains("<think>r2</think>"));
    assert!(prompt.ends_with(&format!(
        "<tool_result>value</tool_result>{ASSISTANT}{THINK_START}"
    )));
    history.push(Message::new("user", "q3"));
    let next = thinking(&history);
    assert!(!next.contains("r2"));
    assert!(next.ends_with(&format!("q3{ASSISTANT}{THINK_START}")));
}
#[test]
fn merge_tool_messages_creates_tool_result_blocks() {
    let history = messages(
        r#"[{"role":"assistant","content":"","tool_calls":[]},{"role":"tool","tool_call_id":"a","content":"r1"},{"role":"tool","tool_call_id":"b","content":"r2"}]"#,
    );
    let merged = merge_tool_messages(&history);
    assert_eq!(merged[1].role, "user");
    assert_eq!(
        merged[1].content_blocks.as_ref().unwrap(),
        &vec![
            value(r#"{"type":"tool_result","tool_use_id":"a","content":"r1"}"#),
            value(r#"{"type":"tool_result","tool_use_id":"b","content":"r2"}"#)
        ]
    );
    assert_eq!(chat(&history), format!("{BOS}{EOS}{USER}<tool_result>r1</tool_result>\n\n<tool_result>r2</tool_result>{ASSISTANT}{THINK_END}"));
}
#[test]
fn v41_task_sp_token() {
    let history = messages(r#"[{"role":"user","content":"classify me","task":"query"}]"#);
    assert_eq!(chat(&history), format!("{BOS}{USER}classify me<｜query｜>"));
}

macro_rules! golden {
    ($name:ident, $input:literal, $output:literal) => {
        #[test]
        fn $name() {
            let cases = cases_from_json(include_str!(concat!(
                "../../../tests/fixtures/deepseek_v41_encoding/",
                $input
            )))
            .unwrap();
            let actual = encode_case(&cases[0], ThinkingMode::Chat).unwrap();
            assert_eq!(
                actual.as_str(),
                include_str!(concat!(
                    "../../../tests/fixtures/deepseek_v41_encoding/",
                    $output
                ))
            );
        }
    };
}
golden!(
    examples_encoding_golden_1,
    "test_input_1.json",
    "test_output_1.txt"
);
golden!(
    examples_encoding_golden_2,
    "test_input_2.json",
    "test_output_2.txt"
);
golden!(
    examples_encoding_golden_3,
    "test_input_3.json",
    "test_output_3.txt"
);
golden!(
    examples_encoding_golden_4,
    "test_input_4.json",
    "test_output_4.txt"
);
golden!(
    examples_encoding_golden_5,
    "test_input_5.json",
    "test_output_5.txt"
);
#[test]
fn examples_v41_output_uses_v41_format_markers() {
    let out1 = include_str!("../../../tests/fixtures/deepseek_v41_encoding/test_output_1.txt");
    assert!(out1.contains(CALLS_START));
    assert!(out1.contains("<｜DSML｜ invoke name=\"get_weather\">"));
    assert!(!out1.contains("<｜DSML｜tool_calls>"));
    let out5 = include_str!("../../../tests/fixtures/deepseek_v41_encoding/test_output_5.txt");
    assert!(out5.starts_with(&format!("{BOS}{}", budget(100))));
    assert_eq!(out5.matches(IMAGE_PLACEHOLDER).count(), 2);
}
#[test]
fn examples_vl_txt_and_json_encode_identically() {
    let text = EXAMPLE_TEXT
        .trim_end_matches('\n')
        .rsplit("\n\n")
        .next()
        .unwrap();
    let mut message = Message::new("user", "");
    message.content = Some(parse_tagged_text(text).unwrap());
    let tagged =
        encode_messages_with_context(&[message], &[], options(ThinkingMode::Chat)).unwrap();
    let cases = cases_from_json(EXAMPLES).unwrap();
    let structured = encode_case(&cases[0], ThinkingMode::Chat).unwrap();
    assert_eq!(tagged, structured);
    assert_eq!(
        structured.images,
        vec![
            value(r#"{"type":"image","url":"examples/images/carrots.jpeg"}"#),
            value(r#"{"type":"image","url":"examples/images/corn.jpeg"}"#)
        ]
    );
}
#[test]
fn examples_harmony_cases_encode() {
    let cases = cases_from_json(EXAMPLES).unwrap();
    let prompt = thinking(&cases[1].messages);
    assert!(prompt.contains(&budget(75)));
    // The upstream assertion expects a calls block in the tools instructions, not an executed call.
    assert!(encode_case(&cases[2], ThinkingMode::Chat)
        .unwrap()
        .as_str()
        .contains(CALLS_START));
    let prompt = encode_case(&cases[3], ThinkingMode::Chat)
        .unwrap()
        .into_text();
    assert!(prompt.contains("<｜System｜>Mid-conversation instruction update"));
    assert!(prompt.ends_with(&format!("{ASSISTANT}{THINK_END}")));
}

// Additional acceptance boundaries not explicitly asserted by the upstream cases.
#[test]
fn argument_normalization_preserves_order_and_original_non_object_fallbacks() {
    for (arguments, parameters) in [
        (r#"{"z":"first","a":{"b":2,"a":1}}"#, "<｜DSML｜ parameter name=\"z\" string=\"true\">first</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"a\" string=\"false\">{\"b\": 2, \"a\": 1}</｜DSML｜ parameter>"),
        (r#""{\"z\":\"first\",\"a\":2}""#, "<｜DSML｜ parameter name=\"z\" string=\"true\">first</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"a\" string=\"false\">2</｜DSML｜ parameter>"),
        (r#""\"{\\\"z\\\":\\\"first\\\",\\\"a\\\":2}\"""#, "<｜DSML｜ parameter name=\"z\" string=\"true\">first</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"a\" string=\"false\">2</｜DSML｜ parameter>"),
        (r#""not json""#, "<｜DSML｜ parameter name=\"arguments\" string=\"true\">not json</｜DSML｜ parameter>"),
        (r#""[1,2]""#, "<｜DSML｜ parameter name=\"arguments\" string=\"true\">[1,2]</｜DSML｜ parameter>"),
        ("[1,2]", "<｜DSML｜ parameter name=\"arguments\" string=\"false\">[1, 2]</｜DSML｜ parameter>"),
        ("null", "<｜DSML｜ parameter name=\"arguments\" string=\"false\">null</｜DSML｜ parameter>"),
    ] {
        let mut history = messages(TOOL_CALL_MESSAGES); history[1].tool_calls[0].function.arguments = value(arguments);
        assert_eq!(render_message(1, &history, options(ThinkingMode::Chat)).unwrap(), format!("summary\n\n{CALLS_START}\n<｜DSML｜ invoke name=\"lookup\">\n{parameters}\n</｜DSML｜ invoke>\n{CALLS_END}{EOS}"), "{arguments}");
    }
}

#[test]
fn tool_results_use_both_id_locations_without_moving_text_or_unknown_ids() {
    for location in ["id", "function.id"] {
        let mut history = messages(
            r#"[{"role":"assistant","tool_calls":[{"id":"a","function":{"name":"a","arguments":"{}"}},{"id":"b","function":{"name":"b","arguments":"{}"}}]},{"role":"user","content_blocks":[{"type":"tool_result","tool_use_id":"b","content":"B"},{"type":"text","text":"between"},{"type":"tool_result","tool_use_id":"a","content":"A"},{"type":"tool_result","tool_use_id":"unknown","content":"U"}]}]"#,
        );
        if location == "function.id" {
            for call in &mut history[0].tool_calls {
                call.function.id = call.id.take();
            }
        }
        let encoded = chat(&history);
        assert!(encoded.ends_with(&format!("{USER}<tool_result>A</tool_result>\n\nbetween\n\n<tool_result>U</tool_result>\n\n<tool_result>B</tool_result>{ASSISTANT}{THINK_END}")), "{location}");
    }
}

#[test]
fn parser_rejects_malformed_and_trailing_dsml() {
    for malformed in [
        format!("{TOOL_OUTPUT}trailing"),
        TOOL_OUTPUT.replace(CALLS_END, &format!("{CALLS_END}trailing")),
        TOOL_OUTPUT.replace("</｜DSML｜ invoke>", "junk</｜DSML｜ invoke>"),
        TOOL_OUTPUT.replace("string=\"false\">2", "string=\"false\">not-json"),
        TOOL_OUTPUT.replace("string=\"true\"", "string=\"maybe\""),
        TOOL_OUTPUT.replace("name=\"limit\"", "name=\"query\""),
        TOOL_OUTPUT.replace(CALLS_END, ""),
        TOOL_OUTPUT.replace("</｜DSML｜ parameter>", ""),
        format!("text{EOS}trailing{EOS}"),
    ] {
        assert!(
            parse_completion(&malformed, ThinkingMode::Thinking).is_err(),
            "{malformed}"
        );
    }
    assert!(parse_completion(&format!("text{EOS}trailing"), ThinkingMode::Chat).is_err());
    assert!(parse_tool_calls_body(
        "\n<｜DSML｜ invoke name=\"x\">\n\n</｜DSML｜ invoke>\ntrailing"
    )
    .is_err());
}

#[test]
fn parser_preserves_valid_code_and_raw_json_snippets() {
    let source = "if x < y:\n    print(\"</｜DSML｜ calls>\")\n\n<image>not-an-image</image>";
    let completion = format!("\n\n{CALLS_START}\n<｜DSML｜ invoke name=\"edit\">\n<｜DSML｜ parameter name=\"source\" string=\"true\">{source}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"config\" string=\"false\">{{ \"z\": [2, 1], \"a\": true }}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n{CALLS_END}{EOS}");
    let parsed = parse_completion(&completion, ThinkingMode::Chat).unwrap();
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        format!(
            "{{\"source\": {}, \"config\": {{ \"z\": [2, 1], \"a\": true }}}}",
            serde_json::to_string(source).unwrap()
        )
    );
    assert_eq!(
        value(&parsed.tool_calls[0].function.arguments).field("source"),
        source
    );
}

#[test]
fn context_and_empty_arguments_roundtrip_without_bos_or_effort_prefix() {
    let history = messages(
        r#"[{"role":"user","content":"question"},{"role":"assistant","reasoning_content":"reason","tool_calls":[{"function":{"name":"lookup","arguments":"{}"}}]}]"#,
    );
    let result = encode_messages_with_context(
        &history[1..],
        &history[..1],
        options(ThinkingMode::Thinking),
    )
    .unwrap();
    assert_eq!(result.as_str(), format!("reason{THINK_END}\n\n{CALLS_START}\n<｜DSML｜ invoke name=\"lookup\">\n\n</｜DSML｜ invoke>\n{CALLS_END}{EOS}"));
    assert_eq!(
        parse_completion(result.as_str(), ThinkingMode::Thinking)
            .unwrap()
            .tool_calls[0]
            .function
            .arguments,
        "{}"
    );
}

#[test]
fn native_developer_roles_and_literal_image_tokens_cannot_be_silently_discarded() {
    let history = [
        Message::new("developer", "policy"),
        Message::new("user", "question"),
    ];
    assert!(encode_messages(&history, options(ThinkingMode::Thinking)).is_err());
    let history = [
        Message::new("user", "one"),
        Message::new("user", IMAGE_PLACEHOLDER),
    ];
    assert!(encode_messages(&history, options(ThinkingMode::Chat)).is_err());
    let mut assistant = Message::new("assistant", "answer");
    assistant.reasoning_content = Some(IMAGE_PLACEHOLDER.into());
    assert!(encode_messages(
        &[assistant, Message::new("user", "new turn")],
        options(ThinkingMode::Thinking)
    )
    .is_err());
}

#[test]
fn text_joins_tasks_response_formats_and_tools_keep_native_boundaries() {
    let history = messages(
        r#"[{"role":"system","content":"policy","response_format":{"z":1,"a":2}},{"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]},{"role":"user","content":"three"}]"#,
    );
    assert_eq!(chat(&history), format!("{BOS}{SYSTEM}policy\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{{\"z\": 1, \"a\": 2}}{USER}one\n\ntwo\n\nthree{ASSISTANT}{THINK_END}"));
    let history = messages(
        r#"[{"role":"user","content":"classify","task":"action"},{"role":"assistant","content":"Search","reasoning_content":"not a thought"}]"#,
    );
    assert_eq!(
        thinking(&history),
        format!(
            "{BOS}{}{USER}classify{ASSISTANT}{THINK_START}<｜action｜>Search{EOS}",
            budget(75)
        )
    );
    let mut system = Message::new("system", "policy");
    system.tools.push(tool());
    let mut history = messages(
        r#"[{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"keep"},{"role":"user","content":"q2"}]"#,
    );
    history.insert(0, system);
    assert!(thinking(&history).contains("<think>keep</think>a1"));
}

#[test]
fn ordered_json_matches_python_numbers_and_duplicate_key_semantics() {
    assert_eq!(
        value(r#"{"z":1,"a":2,"z":3,"nested":{"b":2,"a":1},"tiny":1e-7,"large":1e20,"float":1.0}"#)
            .python_json(),
        r#"{"z": 3, "a": 2, "nested": {"b": 2, "a": 1}, "tiny": 1e-07, "large": 1e+20, "float": 1.0}"#
    );
}

#[test]
fn tagged_text_and_images_reject_invalid_sources_without_file_access() {
    for text in [
        "<image>",
        "</image>",
        "<image></image>",
        "x</image><image>y</image>",
    ] {
        assert!(parse_tagged_text(text).is_err());
    }
    for block in [
        r#"{"type":"image_url","image_url":{"url":""}}"#,
        r#"{"type":"image"}"#,
    ] {
        let mut message = Message::new("user", "");
        message.content_blocks = Some(vec![value(block)]);
        assert!(encode_messages(&[message], options(ThinkingMode::Chat)).is_err());
    }
    let history = messages(
        r#"[{"role":"user","content":[{"type":"image","source":{"type":"base64","data":"abc"}},{"type":"image","data":"xyz"}]}]"#,
    );
    let encoded = encode_messages_with_context(&history, &[], options(ThinkingMode::Chat)).unwrap();
    assert_eq!(
        encoded.images,
        vec![
            value(r#"{"type":"image","source":{"type":"base64","data":"abc"}}"#),
            value(r#"{"type":"image","data":"xyz"}"#)
        ]
    );
}

#[test]
fn nullable_openai_fields_and_reference_context_remain_usable() {
    let cases = cases_from_json(r#"{"messages":[{"role":"assistant","content":"answer","tool_calls":null,"tools":null}],"context":null}"#).unwrap();
    assert_eq!(
        encode_case(&cases[0], ThinkingMode::Chat).unwrap().as_str(),
        format!("{BOS}answer{EOS}")
    );
}

#[test]
fn nested_tool_result_text_cannot_inject_image_control_tokens() {
    let mut message = Message::new("user", "");
    message.content_blocks = Some(vec![OrderedValue::Object(vec![
        ("type".into(), OrderedValue::String("tool_result".into())),
        (
            "content".into(),
            OrderedValue::String(IMAGE_PLACEHOLDER.into()),
        ),
    ])]);
    assert!(encode_messages(&[message], options(ThinkingMode::Chat)).is_err());
}
