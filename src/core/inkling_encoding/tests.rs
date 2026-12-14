use super::*;
use serde_json::json;
use std::path::PathBuf;

mod panels;

#[test]
fn argument_order_precision_and_duplicate_rejection() {
    let encode =
        |s: &str, sort| -> Result<String> { super::json::object(serde_json::from_str(s)?, sort) };
    let raw = r#"{"z":{"r":1e-6,"b":[]},"a":184467440737095516161}"#;
    assert_eq!(
        encode(raw, false).unwrap(),
        r#"{"a":184467440737095516161,"z":{"r":1e-06,"b":[]}}"#
    );
    assert_eq!(
        encode(raw, true).unwrap(),
        r#"{"a":184467440737095516161,"z":{"b":[],"r":1e-06}}"#
    );
    for bad in [
        r#"{"x":1,"\u0078":2}"#,
        r#"{"p":[{"a":2,"a":1}]}"#,
        r#"{"n":1e400}"#,
        "[]",
        "null",
    ] {
        assert!(encode(bad, false).is_err(), "{bad}");
    }
}

fn ids(v: &Value) -> Vec<u32> {
    serde_json::from_value(v.clone()).unwrap()
}
fn exact(actual: &[u32], expected: &Value, what: &str) {
    let expected = ids(expected);
    if actual != expected {
        let at = actual
            .iter()
            .zip(&expected)
            .take_while(|(a, b)| a == b)
            .count();
        panic!(
            "{what} token {at}: {:?} != {:?}",
            actual.get(at),
            expected.get(at)
        );
    }
}
fn check_parse(tok: &InklingTokenizer, case: &Value, prior: usize, negative: bool) {
    let seq = ids(&case["ids"]);
    for stride in [1, 3, seq.len()] {
        let mut parser = Parser::new(tok, prior);
        let mut messages = vec![];
        let mut counts = vec![];
        let mut chunks = vec![];
        let mut result = Ok(());
        for (i, part) in seq.chunks(stride).enumerate() {
            result = parser.feed(part, |event| match event {
                Event::Delta(c, text) => chunks.push(json!([i * stride, format!("{c:?}"), text])),
                Event::Complete { message, tokens } => {
                    counts.push(tokens);
                    messages.push(match message {
                        Output::Content(c, text) => json!([format!("{c:?}"), text]),
                        Output::InvokeTool {
                            name,
                            arguments,
                            id,
                        } => {
                            let pairs = serde_json::from_str::<super::json::Fields>(&arguments)
                                .unwrap()
                                .0
                                .into_iter()
                                .map(|(k, v)| json!([k, v.get()]))
                                .collect::<Vec<_>>();
                            json!(["InvokeTool", name, pairs, id])
                        }
                        Output::InvokeText { name, text, id } => {
                            json!(["InvokeText", name, text, id])
                        }
                        Output::EndSampling => json!(["ModelEndSampling"]),
                    });
                }
            });
            if result.is_err() {
                break;
            }
        }
        result = result.and_then(|_| parser.finish());
        if negative {
            assert!(
                result.is_err() && messages.is_empty() && chunks.is_empty(),
                "{case}"
            );
            continue;
        }
        result.unwrap();
        assert_eq!(json!(messages), case["messages"]);
        assert_eq!(json!(counts), case["counts"]);
        if stride == 1 {
            assert_eq!(json!(chunks), case["chunks"]);
        }
    }
}

#[test]
#[ignore = "requires the ADR-070 H tokenizer and template assets"]
fn native_history_bridge_and_stream_goldens() -> Result<()> {
    let root = PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let tok = InklingTokenizer::load(&root)?;
    let f: Value = serde_json::from_str(include_str!(
        "../../../scripts/fixtures/adr070-render-oracle.json"
    ))?;
    let render = |v: Value, sizes: &[ImageSize]| -> Result<Prompt> {
        tok.render(&serde_json::from_str(&v.to_string())?, sizes)
    };
    for (key, expected) in f["effort"].as_object().unwrap() {
        if key.starts_with("R:") {
            continue;
        }
        let mut chat = json!({"messages":[{"role":"user","content":"Hi"}]});
        if key != "absent" {
            let val = key.trim_start_matches("H:");
            chat["reasoning_effort"] = val.parse::<f64>().map_or_else(|_| json!(val), |x| json!(x));
        }
        exact(&render(chat, &[])?.ids, expected, key);
    }
    let all = &f["messages"].as_array().unwrap()[..];
    let prompt = render(json!({"messages":&all[..2],"tools":f["tools"]}), &[])?;
    exact(&prompt.ids, &f["prompt"], "prompt");
    let parse = |slice: &[Value]| {
        serde_json::from_str::<Vec<Message>>(&serde_json::to_string(slice).unwrap()).unwrap()
    };
    let completion = prompt.bridge(&tok, &parse(&all[2..3]), &[])?;
    exact(&completion.ids, &f["multiple"]["ids"], "completion");
    assert_eq!(completion.call_count(), 2);
    let suffix = completion.bridge(&tok, &parse(&all[3..]), &[])?;
    exact(&suffix.ids, &f["bridge"], "reverse order tool results");
    let mut total = ids(&f["prompt"]);
    total.extend(ids(&f["multiple"]["ids"]));
    total.extend(&suffix.ids);
    assert_eq!(
        render(json!({"messages":all,"tools":f["tools"]}), &[])?.ids,
        total
    );
    check_parse(&tok, &f["multiple"], 0, false);
    for (key, case) in f["parser"].as_object().unwrap() {
        check_parse(
            &tok,
            case,
            suffix.call_count(),
            key == "duplicate" || case.get("error0").is_some(),
        );
    }
    let image = ImageSize {
        width: 83,
        height: 41,
    };
    let user = json!({"role":"user","content":[{"type":"image"}]});
    let p = render(json!({"messages":[user]}), &[image])?;
    exact(&p.ids, &f["user_image"], "user image");
    assert_eq!(p.images.len(), 1);
    assert_eq!(&p.ids[p.images[0].clone()], &[PATCH; 6]);
    let call = json!({"role":"assistant","tool_calls":[{"id":"i","type":"function","function":{"name":"run","arguments":{}}}]});
    let tool = json!({"role":"tool","tool_call_id":"i","content":[{"type":"image"}]});
    let next = render(json!({"messages":[call]}), &[])?.bridge(
        &tok,
        &parse(std::slice::from_ref(&tool)),
        &[image],
    )?;
    let expected = ids(&f["tool_image"]);
    let start = expected.iter().position(|&id| id == TOOL).unwrap();
    assert_eq!(next.ids, expected[start..]);
    for bad in [json!(true), json!(-0.1), json!(1), json!("urgent")] {
        assert!(render(json!({"messages":[],"reasoning_effort":bad}), &[]).is_err());
    }
    for bad in [
        json!([tool]),
        json!([user]),
        json!([call, call]),
        json!([{"role":"unknown","content":"Hi"}]),
        json!([{"role":"user","content":[{"type":"audio"}]}]),
        json!([call,{"role":"tool","name":"wrong","tool_call_id":"i","content":"x"}]),
    ] {
        assert!(render(json!({"messages":bad}), &[]).is_err());
    }
    for size in [
        ImageSize {
            width: 0,
            height: 1,
        },
        ImageSize {
            width: u32::MAX,
            height: u32::MAX,
        },
    ] {
        assert!(render(json!({"messages":[user]}), &[size]).is_err());
    }
    assert!(render(json!({"messages":[]}), &[image]).is_err());
    for args in [r#""{}""#, r#"{"x":1,"x":2}"#, "[1]", "{", "null"] {
        let mut bad = call.clone();
        bad["tool_calls"][0]["function"]["arguments"] = json!(args);
        assert!(render(json!({"messages":[bad]}), &[]).is_err());
    }
    for bad in [
        &[ASSISTANT, TEXT, 157, END][..],
        &[ASSISTANT, IMAGE, PATCH],
        &[EOS, EOS],
        &[TOKENS],
        &[199999],
    ] {
        let mut parser = Parser::new(&tok, 0);
        assert!(parser.feed(bad, |_| {}).is_err());
    }
    let config: Value = serde_json::from_slice(&asset(&root, "tokenizer_config.json")?)?;
    for (rank, v) in config["added_tokens_decoder"].as_object().unwrap() {
        let spelling = v["content"].as_str().unwrap();
        let seq = tok.ordinary(spelling)?;
        assert!(seq.iter().all(|&id| id < ORDINARY));
        assert_eq!(tok.decode_bytes(&seq)?, tok.decode_bytes(&[rank.parse()?])?);
    }
    let bytes = asset(&root, "tiktoken/tokenizer.model")?;
    for (id, line) in std::str::from_utf8(&bytes)?.lines().enumerate() {
        let original = STANDARD.decode(line.split_once(' ').unwrap().0)?;
        assert_eq!(tok.decode_bytes(&[id as u32])?, original, "rank {id}");
    }
    let tmp = tempfile::tempdir()?;
    let mut wrong = asset(&root, "tokenizer.json")?;
    wrong[0] ^= 1;
    std::fs::write(tmp.path().join("tokenizer.json"), wrong)?;
    assert!(
        matches!(InklingTokenizer::load(tmp.path()),Err(e) if e.to_string().contains("identity mismatch"))
    );
    Ok(())
}
