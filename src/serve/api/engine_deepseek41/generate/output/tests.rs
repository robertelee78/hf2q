use super::*;
use crate::serve::api::{engine::ToolCallPolicy, registry::DEEPSEEK41, sse::DeltaKind};

#[test]
fn split_stop_never_publishes_the_marker_or_the_rest_of_the_piece() -> Result<()> {
    let params = SamplingParams {
        stop_strings: vec!["".into(), "界END".into(), "END".into()],
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(8);
    let mut stream = Output::new(&params, None, Some(&tx), Instant::now());
    let mut unary = Output::new(&params, None, None, Instant::now());
    for (output, events) in [(&mut stream, Some(&tx)), (&mut unary, None)] {
        assert!(!output.push("before界E", &params.stop_strings, events)?);
        assert!(!output.push("x界", &params.stop_strings, events)?);
        assert!(output.push("ENDafter", &params.stop_strings, events)?);
    }
    let answer = unary.finish("stop", None)?;
    assert_eq!(answer.text, "before界Ex");
    stream.finish("stop", Some(&tx))?;
    let mut text = String::new();
    while let Ok(event) = rx.try_recv() {
        match event {
            GenerationEvent::Delta { kind: DeltaKind::Content, text: part } => text.push_str(&part),
            other => panic!("unexpected event {other:?}"),
        }
    }
    assert_eq!(text, answer.text);
    Ok(())
}

#[test]
fn seeded_close_and_spaced_call_split_across_pieces() -> Result<()> {
    let params = SamplingParams {
        reasoning_forced_open: true,
        tool_call_policy: ToolCallPolicy::Constrained,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(16);
    let mut stream = Output::new(&params, Some(&DEEPSEEK41), Some(&tx), Instant::now());
    let mut unary = Output::new(&params, Some(&DEEPSEEK41), None, Instant::now());
    for fragment in [
        "inspect",
        "</thi",
        "nk>\n\n<｜DSML｜ ca",
        "lls>\n<｜DSML｜ invoke name=\"read\">\n",
        "<｜DSML｜ parameter name=\"path\" string=\"true\">src/lib.rs",
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ] {
        assert!(!stream.push(fragment, &params.stop_strings, Some(&tx))?);
        assert!(!unary.push(fragment, &params.stop_strings, None)?);
    }
    let answer = unary.finish("tool_calls", None)?;
    assert_eq!(answer.reasoning_text.as_deref(), Some("inspect"));
    assert_eq!(answer.reasoning_tokens, Some(1));
    assert!(answer.text.starts_with(CALLS_START));
    let streamed = stream.finish("tool_calls", Some(&tx))?;
    assert_eq!(streamed.finish_reason, "tool_calls");
    assert_eq!(streamed.reasoning_tokens, answer.reasoning_tokens);
    assert!(streamed.first_visible.is_some());
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    while let Ok(event) = rx.try_recv() {
        match event {
            GenerationEvent::Delta { kind: DeltaKind::Reasoning, text } => reasoning.push_str(&text),
            GenerationEvent::ToolCallDelta {
                index: 0, id: Some(id), name: Some(name), arguments: Some(args), ..
            } => {
                assert!(!id.is_empty());
                calls.push((name, serde_json::from_str::<serde_json::Value>(&args)?));
            }
            other => panic!("unexpected event {other:?}"),
        }
    }
    assert_eq!(reasoning, "inspect");
    assert_eq!(calls, [("read".to_string(), serde_json::json!({"path":"src/lib.rs"}))]);
    Ok(())
}

#[test]
fn incremental_policy_follows_only_settled_stream_boundaries() -> Result<()> {
    let params = SamplingParams {
        reasoning_forced_open: true,
        tool_call_policy: ToolCallPolicy::Constrained,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(16);
    let mut stream = Output::new(&params, Some(&DEEPSEEK41), Some(&tx), Instant::now());
    let unary = Output::new(&params, Some(&DEEPSEEK41), None, Instant::now());
    assert!(!unary.incremental());
    assert!(stream.incremental());
    for (policy, incremental) in [
        (ToolCallPolicy::Auto, false),
        (ToolCallPolicy::AutoLazyGrammar, true),
    ] {
        let params = SamplingParams {
            tool_call_policy: policy,
            ..Default::default()
        };
        let chat = Output::new(&params, Some(&DEEPSEEK41), Some(&tx), Instant::now());
        assert_eq!(chat.incremental(), incremental);
    }
    for (fragment, visible) in [
        ("inspect</think>\n\n<｜DSML｜ ca", true),
        ("lls>\n<｜DSML｜ invoke name=\"read\">\n", false),
        (
            "<｜DSML｜ parameter name=\"path\" string=\"true\">lib.rs</｜DSML｜ parameter>\n",
            false,
        ),
        ("</｜DSML｜ invoke>\n</｜DSML｜ calls>", true),
    ] {
        let before = stream.incremental();
        stream.push(fragment, &[], None)?;
        assert_eq!(stream.incremental(), before);
        stream.publish(Some(&tx))?;
        assert_eq!(stream.incremental(), visible);
    }
    stream.finish("tool_calls", Some(&tx))?;
    let mut calls = Vec::new();
    while let Ok(event) = rx.try_recv() {
        if let GenerationEvent::ToolCallDelta {
            name: Some(name),
            arguments: Some(args),
            ..
        } = event
        {
            calls.push((name, serde_json::from_str::<serde_json::Value>(&args)?));
        }
    }
    assert_eq!(
        calls,
        [("read".to_string(), serde_json::json!({"path":"lib.rs"}))]
    );
    Ok(())
}

#[test]
fn prose_and_calls_round_trip_across_verified_block_boundaries() -> Result<()> {
    use crate::core::deepseek_v41_encoding::{encode_json, EncodeOptions, ThinkingMode, EOS};

    let params = SamplingParams {
        tool_call_policy: ToolCallPolicy::AutoLazyGrammar,
        ..Default::default()
    };
    let block = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n\
                 <｜DSML｜ parameter name=\"path\" string=\"true\">lib.rs</｜DSML｜ parameter>\n\
                 </｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for prose in ["Reading.", "Reading.\n", "Reading.  \n\n", "界\n\nNext."] {
        let raw = format!("{prose}\n\n{block}");
        let boundary = prose.len() + 2 + CALLS_START.len();
        for cut in raw
            .char_indices()
            .map(|(i, _)| i)
            .take_while(|&i| i <= boundary)
        {
            let (tx, mut rx) = mpsc::channel(16);
            let mut stream = Output::new(&params, Some(&DEEPSEEK41), Some(&tx), Instant::now());
            for fragment in [&raw[..cut], &raw[cut..]] {
                stream.push(fragment, &[], None)?;
                stream.publish(Some(&tx))?;
            }
            stream.finish("tool_calls", Some(&tx))?;
            let mut content = String::new();
            let mut calls = Vec::new();
            while let Ok(event) = rx.try_recv() {
                match event {
                    GenerationEvent::Delta {
                        kind: DeltaKind::Content,
                        text,
                    } => content.push_str(&text),
                    GenerationEvent::ToolCallDelta {
                        name: Some(name),
                        arguments: Some(arguments),
                        ..
                    } => calls.push(serde_json::json!({
                        "function": {"name": name, "arguments": arguments}
                    })),
                    other => panic!("unexpected event {other:?}"),
                }
            }
            assert_eq!(content, prose, "cut={cut}");
            let echo = serde_json::json!([{
                "role": "assistant", "content": content, "tool_calls": calls
            }]);
            let mut options = EncodeOptions::new(ThinkingMode::Chat);
            options.add_default_bos_token = false;
            assert_eq!(
                encode_json(&echo.to_string(), options)?,
                format!("{raw}{EOS}")
            );
        }
    }
    Ok(())
}

#[test]
fn trailing_newlines_without_a_call_are_released() -> Result<()> {
    let params = SamplingParams::default();
    let (tx, mut rx) = mpsc::channel(8);
    let mut stream = Output::new(&params, Some(&DEEPSEEK41), Some(&tx), Instant::now());
    stream.push("answer.\n\n", &[], Some(&tx))?;
    assert!(matches!(
        rx.try_recv()?,
        GenerationEvent::Delta { kind: DeltaKind::Content, text } if text == "answer."
    ));
    stream.push("<other>\n", &[], Some(&tx))?;
    stream.finish("stop", Some(&tx))?;
    let mut rest = String::new();
    while let Ok(event) = rx.try_recv() {
        match event {
            GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text,
            } => rest.push_str(&text),
            other => panic!("unexpected event {other:?}"),
        }
    }
    assert_eq!(rest, "\n\n<other>\n");
    Ok(())
}

#[test]
fn length_cut_withholds_unfinished_spaced_tools_but_releases_non_stop_text() -> Result<()> {
    let params = SamplingParams {
        tool_call_policy: ToolCallPolicy::AutoLazyGrammar,
        ..Default::default()
    };
    for suffix in ["<｜DSML｜ ca", "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"] {
        let (tx, mut rx) = mpsc::channel(8);
        let mut output = Output::new(&params, Some(&DEEPSEEK41), Some(&tx), Instant::now());
        output.push("answer", &params.stop_strings, Some(&tx))?;
        output.push(suffix, &params.stop_strings, Some(&tx))?;
        assert_eq!(output.finish("length", Some(&tx))?.finish_reason, "length");
        let mut text = String::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                GenerationEvent::Delta { kind: DeltaKind::Content, text: part } => text.push_str(&part),
                other => panic!("unexpected event {other:?}"),
            }
        }
        assert_eq!(text, "answer");
    }
    let mut output = Output::new(&params, Some(&DEEPSEEK41), None, Instant::now());
    output.push("if i <", &params.stop_strings, None)?;
    assert_eq!(output.finish("length", None)?.text, "if i <");
    let params = SamplingParams {
        stop_strings: vec!["<end>".into()],
        ..Default::default()
    };
    let mut output = Output::new(&params, None, None, Instant::now());
    output.push("literal <en", &params.stop_strings, None)?;
    assert_eq!(output.finish("length", None)?.text, "literal <en");
    Ok(())
}

#[test]
fn flushing_incomplete_utf8_does_not_charge_another_reasoning_token() -> Result<()> {
    let params = SamplingParams {
        reasoning_forced_open: true,
        ..Default::default()
    };
    let mut output = Output::new(&params, Some(&DEEPSEEK41), None, Instant::now());
    output.push("", &params.stop_strings, None)?;
    output.push_text("\u{fffd}", &params.stop_strings, None)?;
    let answer = output.finish("length", None)?;
    assert_eq!(answer.reasoning_text.as_deref(), Some("\u{fffd}"));
    assert_eq!(answer.reasoning_tokens, Some(1));
    Ok(())
}
