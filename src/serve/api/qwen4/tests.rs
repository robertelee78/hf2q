use super::*;
use crate::core::qwen4_encoding::{BASE, CALL, END_CALL, END_THINK, EOS, VOCAB};
use crate::serve::api::{
    grammar::{json_schema::schema_to_gbnf, mask::mask_invalid_tokens_with_eog},
    schema::{Tool, ToolChoiceValue},
    state::ServerConfig,
};
use anyhow::Context;
use serde_json::{json, Value};
use std::path::PathBuf;

fn definitions() -> Value {
    json!([
        {"type":"function","function":{"name":"write_file","parameters":{
            "type":"object","required":["body","mode"],"additionalProperties":false,
            "properties":{"mode":{"type":"integer","minimum":1,"maximum":3},
                "body":{"type":"string"},"options":{"type":"object","properties":{"dry":{"type":"boolean"}},"required":["dry"],"additionalProperties":false}}
        }}},
        {"type":"function","function":{"name":"read_file","parameters":{
            "type":"object","required":["path"],"properties":{"path":{"enum":["true","42"]}}
        }}}
    ])
}

fn write_call(body: &str) -> String {
    format!("\n<function=write_file>\n<parameter=body>\n{body}\n</parameter>\n<parameter=mode>\n2\n</parameter>\n<parameter=options>\n{{\"dry\": false}}\n</parameter>\n</function>\n")
}

const READ: &str = "\n<function=read_file>\n<parameter=path>\n42\n</parameter>\n</function>\n";

#[test]
fn native_arguments_are_typed_and_complete() -> Result<()> {
    let defs: Vec<Tool> = serde_json::from_value(definitions())?;
    let tools = tools::Tools::compile(&defs, &ToolChoiceValue::Required, true)?;
    let accepts = |body: &str| {
        let mut runtime = tools.initial.clone();
        runtime.accept_bytes(body.as_bytes()) && runtime.is_terminally_accepted()
    };
    for raw in [
        "",
        "true",
        "{\"a\":3}",
        "\n  if a < b && c > d {\r\n    test();\n  }\n\\\n",
        "\r",
    ] {
        let body = write_call(raw);
        assert!(accepts(&body), "{body:?}");
        let call = tools.parse(body.as_bytes())?;
        let args: Value = serde_json::from_str(&call.arguments)?;
        assert_eq!(args, json!({"body":raw,"mode":2,"options":{"dry":false}}));
    }
    assert!(accepts(READ));
    assert_eq!(tools.parse(READ.as_bytes())?.arguments, r#"{"path":"42"}"#);
    let valid = write_call("content");
    for bad in [
        valid.replace("write_file", "shell"),
        valid.replace("\n2\n", "\n4\n"),
        valid.replace("false", "\"false\""),
        valid.replace("<parameter=mode>\n2\n</parameter>\n", ""),
        valid.replace(
            "</function>",
            "<parameter=mode>\n1\n</parameter>\n</function>",
        ),
        valid.replace("</function>", "junk</function>"),
    ] {
        assert!(!accepts(&bad), "accepted {bad:?}");
        assert!(tools.parse(bad.as_bytes()).is_err());
    }
    let named =
        tools::Tools::compile(&defs, &ToolChoiceValue::Function("read_file".into()), false)?;
    assert!(!named.initial.clone().accept_bytes(valid.as_bytes()));
    Ok(())
}

fn single(name: &str, property: Value) -> Result<tools::Tools> {
    let defs: Vec<Tool> = serde_json::from_value(json!([{
        "type":"function","function":{"name":name,"parameters":{
            "type":"object","required":["value"],"additionalProperties":false,
            "properties":{"value":property,"optional":{"type":"string"}}
        }}
    }]))?;
    tools::Tools::compile(&defs, &ToolChoiceValue::Required, false)
}

fn call(name: &str, raw: &str) -> String {
    format!("\n<function={name}>\n<parameter=value>\n{raw}\n</parameter>\n</function>\n")
}

#[test]
fn escaped_function_literals_and_nullable_strings_are_unambiguous() -> Result<()> {
    let name = r#"quote" | "not-a-rule\suffix"#;
    let tools = single(name, json!({"type":["string","null"]}))?;
    for (raw, expected) in [
        ("null", Value::Null),
        (r#""null""#, json!("null")),
        (r#""42""#, json!("42")),
        (r#""\"quoted\"""#, json!("\"quoted\"")),
    ] {
        let wire = call(name, raw);
        let mut g = tools.initial.clone();
        assert!(g.accept_bytes(wire.as_bytes()) && g.is_terminally_accepted());
        let parsed = tools.parse(wire.as_bytes())?;
        assert_eq!(parsed.name, name);
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.arguments)?["value"],
            expected
        );
    }
    for invalid in [call("quote", "null"), call(name, "42"), call(name, "hello")] {
        assert!(!tools.initial.clone().accept_bytes(invalid.as_bytes()));
        assert!(tools.parse(invalid.as_bytes()).is_err());
    }
    let raw = single("write", json!({"type":"string"}))?;
    let parsed = raw.parse(call("write", r#""null""#).as_bytes())?;
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.arguments)?["value"],
        "\"null\""
    );
    Ok(())
}

#[test]
fn constrained_parameter_cannot_consume_a_native_close() -> Result<()> {
    let injected = "x\n</parameter>\n<parameter=optional>\ny";
    let length = injected.chars().count();
    for property in [
        json!({"type":"string","minLength":length,"maxLength":length}),
        json!({"type":"string","pattern":"^x[^Z]+y$"}),
    ] {
        let tools = single("write", property)?;
        let wire = call("write", injected);
        assert!(!tools.initial.clone().accept_bytes(wire.as_bytes()));
        assert!(tools.parse(wire.as_bytes()).is_err());
    }
    let pointer = single("write", json!({"type":"string","format":"json-pointer"}))?;
    let partial = b"\n<function=write>\n<parameter=value>\n/src\n</parameter>\nBAD";
    assert!(!pointer.initial.clone().accept_bytes(partial));
    assert!(single(
        "write",
        json!({"type":"string","pattern":"^x\\n\\x3c/parameter>$"})
    )
    .is_err());
    let line = single(
        "write",
        json!({"type":"string","pattern":"^[^\\r\\n]+\\n$"}),
    )?;
    let code = "    return x < 7\n";
    let wire = call("write", code);
    assert!(line.initial.clone().accept_bytes(wire.as_bytes()));
    assert_eq!(
        serde_json::from_str::<Value>(&line.parse(wire.as_bytes())?.arguments)?["value"],
        code
    );
    Ok(())
}

fn original() -> Result<Qwen4Tokenizer> {
    let path =
        PathBuf::from(std::env::var_os("HF2Q_QWEN4_SOURCE").context("set HF2Q_QWEN4_SOURCE")?);
    Qwen4Tokenizer::load(&path)
}

fn prepare(vocab: &Vocabulary, config: &ServerConfig, fields: Value) -> Result<Request> {
    let mut body =
        json!({"model":"chat","messages":[{"role":"user","content":"check src/lib.rs"}]});
    body.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    request::prepare(&serde_json::to_vec(&body)?, "chat", 8192, config, vocab)
        .map_err(|e| anyhow::anyhow!("{:?}", e.error))
}

#[test]
#[ignore = "requires HF2Q_QWEN4_SOURCE, not model weights"]
fn effort_defaults_and_history_use_original_ids() -> Result<()> {
    let vocab = Vocabulary::new(original()?)?;
    let cfg = ServerConfig::default();
    let default = prepare(&vocab, &cfg, json!({}))?;
    assert!(default.thinking);
    assert_eq!(
        (
            default.sampling.temperature,
            default.sampling.top_k,
            default.sampling.top_p
        ),
        (1.0, 20, 0.95)
    );
    let history = json!([
        {"role":"assistant","reasoning_content":"prior","tool_calls":[
            {"id":"a","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"42\"}"}},
            {"id":"b","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"true\"}"}}]},
        {"role":"tool","tool_call_id":"b","content":"second-result"},
        {"role":"tool","tool_call_id":"a","content":"first-result"},
        {"role":"user","content":"continue"}
    ]);
    for effort in ["off", "low", "high", "xhigh"] {
        let req = prepare(
            &vocab,
            &cfg,
            json!({"messages":history,"reasoning":{"effort":effort},"temperature":0,"top_k":0,"top_p":1}),
        )?;
        assert_eq!(
            (
                req.sampling.temperature,
                req.sampling.top_k,
                req.sampling.top_p
            ),
            (0., 0, 1.)
        );
        assert_eq!(req.thinking, effort != "off");
        assert_eq!(req.prompt.last() == Some(&END_THINK), effort == "off");
        let text = String::from_utf8(vocab.tokenizer.decode_bytes(&req.prompt)?)?;
        assert!(
            text.contains(&format!("Reasoning effort is set to {effort}."))
                && text.contains("prior")
        );
        assert!(text.find("first-result").unwrap() < text.find("second-result").unwrap());
    }
    let req = prepare(
        &vocab,
        &cfg,
        json!({"messages":history,"chat_template_kwargs":{"preserve_thinking":false}}),
    )?;
    assert!(!String::from_utf8(vocab.tokenizer.decode_bytes(&req.prompt)?)?.contains("prior"));
    Ok(())
}

fn raw(vocab: &Vocabulary, b: u8) -> u32 {
    vocab
        .bytes
        .iter()
        .position(|s| s.as_slice() == [b])
        .unwrap() as u32
}

#[test]
#[ignore = "requires HF2Q_QWEN4_SOURCE, not model weights"]
fn raw_vocabulary_utf8_nul_and_schema_masks() -> Result<()> {
    let vocab = Vocabulary::new(original()?)?;
    let schema = json!({"type":"object","additionalProperties":false,"properties":{"city":{"const":"東京"}},"required":["city"]});
    let cfg = ServerConfig {
        gcd_schema_grammar: Some(schema_to_gbnf(&schema)?),
        gcd_schema_locked: true,
        ..Default::default()
    };
    let mut req = prepare(&vocab, &cfg, json!({}))?;
    assert!(!req.thinking);
    let mut g = req.output.take().unwrap();
    let mut row = vec![0.; VOCAB as usize];
    for &byte in r#"{"city":"東京"}"#.as_bytes() {
        row.fill(f32::NEG_INFINITY);
        for id in (0..=255).map(|b| raw(&vocab, b)).chain(EOS) {
            row[id as usize] = 0.;
        }
        mask_invalid_tokens_with_eog(&g, &vocab.bytes, &EOS, &mut row);
        assert!(row[raw(&vocab, byte) as usize].is_finite());
        for illegal in [0, 0xff] {
            assert!(!row[raw(&vocab, illegal) as usize].is_finite());
        }
        for id in EOS {
            assert!(!row[id as usize].is_finite());
        }
        if byte == 0xe6 {
            assert!(!row[raw(&vocab, b'x') as usize].is_finite());
        }
        assert!(g.accept_token(raw(&vocab, byte), &[byte]));
    }
    assert!(g.is_terminally_accepted());
    row.fill(0.);
    mask_invalid_tokens_with_eog(&g, &vocab.bytes, &EOS, &mut row);
    for id in EOS {
        assert!(row[id as usize].is_finite());
    }
    assert!(prepare(&vocab, &cfg, json!({"response_format":{"type":"text"}})).is_err());
    let cfg = ServerConfig::default();
    let mut json_object = prepare(
        &vocab,
        &cfg,
        json!({"response_format":{"type":"json_object"}}),
    )?
    .output
    .unwrap();
    assert!(json_object.accept_bytes(br#"{"value":""#));
    row.fill(0.);
    mask_invalid_tokens_with_eog(&json_object, &vocab.bytes, &EOS, &mut row);
    assert!(!row[raw(&vocab, 0) as usize].is_finite());
    assert!(row[raw(&vocab, b'\\') as usize].is_finite());
    for id in vocab.tokenizer.ordinary(r#"\u0000"}"#)? {
        assert!(json_object.accept_token(id, &vocab.bytes[id as usize]));
    }
    assert!(json_object.is_terminally_accepted());

    let trigger = raw(&vocab, b'{');
    let mut lazy = prepare(
        &vocab,
        &cfg,
        json!({
            "grammar":format!("root ::= <[{trigger}]> \"}}\""),
            "grammar_lazy":true,
            "grammar_triggers":[{"type":0,"token":trigger,"value":"{"}]
        }),
    )?
    .output
    .unwrap();
    assert!(lazy.accept_token(raw(&vocab, b'x'), b"x") && lazy.is_awaiting_trigger());
    assert!(lazy.accept_token(trigger, b"{") && !lazy.is_awaiting_trigger());
    assert!(!lazy.clone().accept_token(raw(&vocab, b'x'), b"x"));
    assert!(lazy.accept_token(raw(&vocab, b'}'), b"}") && lazy.is_terminally_accepted());
    for bad in [CALL, END_CALL, END_THINK, EOS[0], VOCAB, raw(&vocab, 0)] {
        assert!(prepare(
            &vocab,
            &cfg,
            json!({"grammar":format!("root ::= <[{bad}]>")})
        )
        .is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires HF2Q_QWEN4_SOURCE, not model weights"]
fn sampled_and_greedy_gcd_consume_real_rows() -> Result<()> {
    let vocab = Vocabulary::new(original()?)?;
    let cfg = ServerConfig {
        gcd: true,
        ..Default::default()
    };
    let mut row = vec![0.; VOCAB as usize];
    for temperature in [0.0, 0.8] {
        let req = prepare(
            &vocab,
            &cfg,
            json!({"temperature":temperature,"seed":73,"max_tokens":64}),
        )?;
        assert!(!req.thinking);
        let mut decoder = Decode::new(req);
        let mut answer = String::new();
        let prefix = "Here is the technical breakdown.\n\nThe mechanism is ";
        while answer.len() < prefix.len() {
            row.fill(0.);
            for id in [
                CALL,
                END_CALL,
                END_THINK,
                EOS[0],
                EOS[1],
                raw(&vocab, 0),
                raw(&vocab, b'!'),
            ] {
                row[id as usize] = 100.;
            }
            let (_, finish) = decoder.step(&vocab, &mut row, |e| {
                let GenerationEvent::Delta {
                    kind: DeltaKind::Content,
                    text,
                } = e
                else {
                    panic!("non-content GCD output")
                };
                answer.push_str(&text);
                Ok(())
            })?;
            assert!(finish.is_none());
            assert!(prefix.starts_with(&answer) || answer.starts_with(prefix));
        }
        assert!(answer.starts_with(prefix));
    }
    Ok(())
}

#[test]
#[ignore = "requires HF2Q_QWEN4_SOURCE, not model weights"]
fn tool_tokens_mask_early_close_and_preserve_parallel_results() -> Result<()> {
    let vocab = Vocabulary::new(original()?)?;
    let mut row = vec![f32::NEG_INFINITY; VOCAB as usize];
    for choice in ["auto", "required"] {
        let req = prepare(
            &vocab,
            &ServerConfig::default(),
            json!({"tools":definitions(),"tool_choice":choice,"temperature":0,"thinking_token_budget":1,"parallel_tool_calls":true}),
        )?;
        let mut decoder = Decode::new(req);
        let mut events = Vec::new();
        let mut ids = vec![raw(&vocab, b'R'), END_THINK];
        let code = "  if x < 10 {\n    foo();\n  }\n";
        for body in [write_call(code), READ.into()] {
            ids.push(CALL);
            ids.extend(vocab.tokenizer.ordinary(&body)?);
            ids.push(END_CALL);
        }
        ids.push(EOS[1]);
        for (i, &id) in ids.iter().enumerate() {
            row.fill(f32::NEG_INFINITY);
            row[id as usize] = 1.;
            if id < BASE && i > 1 {
                row[END_CALL as usize] = 200.;
            }
            if id == END_THINK || (i == 2 && choice == "required") {
                row[raw(&vocab, b'z') as usize] = 100.;
            }
            if i != 2 || choice == "required" {
                row[EOS[1] as usize] = 10.;
            }
            if id == CALL && i > 2 {
                row[CALL as usize] = 100.;
            }
            let (selected, finish) = decoder.step(&vocab, &mut row, |e| {
                events.push(e);
                Ok(())
            })?;
            assert_eq!(selected, id);
            assert_eq!(finish, (i + 1 == ids.len()).then_some("tool_calls"));
        }
        assert_eq!(decoder.reasoning, 1);
        assert_eq!(decoder.generated.len(), ids.len() - 1);
        assert_eq!(events.len(), 5);
        assert!(
            matches!(&events[0], GenerationEvent::Delta {kind:DeltaKind::Reasoning,text} if text=="R")
        );
        let mut seen = std::collections::HashSet::new();
        for (i, pair) in events[1..].chunks_exact(2).enumerate() {
            let GenerationEvent::ToolCallDelta {
                index,
                id: Some(id),
                name: Some(name),
                arguments: None,
                ..
            } = &pair[0]
            else {
                panic!("not a call")
            };
            assert!(seen.insert(id));
            assert_eq!(*index, i);
            assert_eq!(name, ["write_file", "read_file"][i]);
            let GenerationEvent::ToolCallDelta {
                index: body_index,
                id: None,
                name: None,
                call_type: None,
                arguments: Some(arguments),
            } = &pair[1]
            else {
                panic!("not a completed call")
            };
            assert_eq!(index, body_index);
            let args: Value = serde_json::from_str(arguments)?;
            assert_eq!(args[["body", "path"][i]], [code, "42"][i]);
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires HF2Q_QWEN4_SOURCE and HF2Q_UNSAFE_EXPERIMENTS=1"]
async fn ordinary_http_rejects_bad_controls_and_cancels_queued_stream() -> Result<()> {
    let state = AppState::new(ServerConfig::default());
    let (router, mut jobs) = register(state, ENTRY.arch, "chat".into(), 8192, original()?)?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/v1/chat/completions", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()?;
    for fields in [
        json!({"reasoning_effort":"medium"}),
        json!({"reasoning_effort":42}),
        json!({"reasoning_effort":"off","reasoning":{"enabled":true}}),
        json!({"hf2q_enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}}),
        json!({"enable_thinking":false,"reasoning_effort":"xhigh"}),
        json!({"reasoning":{"effort":"low"},"reasoning_effort":"high"}),
        json!({"preserve_thinking":true,"chat_template_kwargs":{"preserve_thinking":false}}),
        json!({"grammar":"root ::= <[248320]>"}),
        json!({"json_schema":{"type":"object"},"stop":"x"}),
        json!({"tools":definitions(),"tool_choice":{"type":"function","function":{"name":"missing"}}}),
    ] {
        let mut body =
            json!({"model":"chat","messages":[{"role":"user","content":"go"}],"stream":true});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let response = client.post(&url).json(&body).send().await?;
        assert_eq!(response.status(), 400);
        let error: Value = response.json().await?;
        assert!(error["error"]["param"].is_string() && error["error"]["type"].is_string());
        assert!(jobs.try_recv().is_err());
    }
    // Disconnect while a real request waits for prefill. No fake graph or
    // success response: the sender observed by the worker must close.
    let mut response = client
        .post(&url)
        .json(&json!({
            "model":"chat","messages":[{"role":"user","content":"look up the file"}],
            "stream":true, "reasoning_effort":"off", "tools":definitions(), "tool_choice":"required"
        }))
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    assert!(response.chunk().await?.is_some());
    let job = jobs.try_recv()?;
    drop(response);
    tokio::time::timeout(std::time::Duration::from_secs(5), job.tx.closed()).await?;
    server.abort();
    Ok(())
}

#[test]
#[ignore = "exclusive B1 Metal worker; HF2Q_QWEN4_L2_OFFICIAL and HF2Q_QWEN4_SOURCE"]
fn shared_failure_closes_worker_and_every_waiting_response() -> Result<()> {
    use crate::inference::models::qwen4exp::ple;
    use crate::serve::{
        api::engine::EngineMode, kv_persist::lcp_registry::LcpResumeBudget,
        multi_model::EngineConfig, operator_settings, qwen4_admission, resident_memory,
    };
    let path = PathBuf::from(std::env::var("HF2Q_QWEN4_L2_OFFICIAL")?);
    let config = EngineConfig {
        experimental_qwen4_ple: Some(ple::Placement::SsdPrefetch),
        engine_mode: EngineMode::SlotAware { max_slots: 4 },
        requested_context: operator_settings::requested_context(Some(128), None)
            .map_err(anyhow::Error::msg)?,
        // Match serve_qwen4_opencode.sh rather than reserving the generic 8 GiB registry.
        lcp_resume_budget: LcpResumeBudget::from_bytes(16 << 20),
        slot_spill_budget_bytes: Some(0),
        kv_cache_budget_bytes: Some(0),
        ..Default::default()
    };
    assert_eq!(resident_memory::process().total(), 0);
    let expected = hex::decode("3f4a5a6ee7c64b8981f673425568ad5ed9ee445d4901151b10d6e2ad8f21ace3")?
        .try_into()
        .unwrap();
    let mut runtime = qwen4_admission::activate(&path, &config, expected, u64::MAX, false)?;
    // Force a real cache-transaction failure after the joined native head.
    // This is not a production fault switch and does not change any kernel.
    runtime.pending = 0;
    let peak = runtime.peak;
    let vocab = Arc::new(Vocabulary::new(original()?)?);
    let state = AppState::new(ServerConfig::default());
    let shutdown = Arc::default();
    let (jobs, receiver) = mpsc::channel(5);
    let mut replies = Vec::new();
    for i in 0..5 {
        let (tx, rx) = mpsc::channel(2);
        replies.push(rx);
        let req = prepare(
            &vocab,
            &state.config,
            json!({"reasoning_effort":"off","max_tokens":8}),
        )?;
        jobs.try_send(Job {
            id: format!("failure-{i}"),
            req,
            vocab: vocab.clone(),
            tx,
            metrics: state.metrics.clone(),
            start: Instant::now(),
            timeout: 0,
            namespace: [i; 32],
            shutdown: Arc::clone(&shutdown),
        })
        .map_err(|_| anyhow::anyhow!("unexpected queue refusal"))?;
    }
    let (send, ready) = std::sync::mpsc::sync_channel(1);
    let error = worker::run(runtime, receiver, send, shutdown).unwrap_err();
    assert_eq!(ready.recv()?.peak, peak);
    assert!(error.to_string().contains("pending payload"), "{error:#}");
    assert!(jobs.is_closed());
    for mut reply in replies {
        assert!(matches!(
            reply.blocking_recv(),
            Some(GenerationEvent::Error(_))
        ));
        assert!(reply.blocking_recv().is_none());
    }
    assert_eq!(resident_memory::process().total(), 0);
    eprintln!(
        "{}",
        json!({"error":error.to_string(),"active":4,"queued":1,"terminals":5,"committed":0,"closed":true,"ledger_bytes":resident_memory::process().total()})
    );
    Ok(())
}
