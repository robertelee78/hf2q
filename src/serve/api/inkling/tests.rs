use super::*;
use crate::core::inkling_encoding::{Chat, InklingTokenizer, CALL, END, EOS, THINK, TOKENS};
use std::path::PathBuf;

pub(crate) mod panel;

/// Replay a plain, effort-none completion with the same channel masks as
/// the HTTP consumer. Raw argmax alone does not apply the reasoning budget.
pub(crate) struct GreedyControl(Vocabulary);

impl GreedyControl {
    pub(crate) fn new(tok: InklingTokenizer) -> Result<Self> {
        Ok(Self(Vocabulary::new(tok)?))
    }

    pub(crate) fn tokenizer(&self) -> &InklingTokenizer {
        &self.0.tokenizer
    }

    pub(crate) fn decoder(
        &self,
        body: &[u8],
        context: usize,
        prompt: &[u32],
    ) -> Result<impl FnMut(&mut [f32]) -> Result<u32> + '_> {
        let mut req = request::prepare(
            body,
            context,
            &Defaults::default(),
            &self.0,
            &Default::default(),
        )
        .map_err(|e| anyhow::anyhow!("invalid recovery request: {e:?}"))?;
        ensure!(req.prompt == prompt && req.budget == 0 && req.sampling.temperature == 0.);
        let mut decoder = decode::Decode::new(&req, &self.0);
        Ok(move |logits: &mut [f32]| {
            let (token, finish) = decoder.step(&mut req, logits, |_| Ok(()))?;
            ensure!(decoder.reasoning == 0);
            ensure!(
                finish == (token == EOS).then_some("stop"),
                "incomplete recovery reply"
            );
            Ok(token)
        })
    }
}

#[test]
fn inkling_dose_without_a_vector_is_not_silently_ignored() {
    use clap::Parser;
    let err = crate::cli::Cli::try_parse_from([
        "hf2q",
        "inkling-control",
        "--model",
        "bundle.hf2q.json",
        "--source",
        "tokenizer",
        "--glp-alpha",
        "0",
    ])
    .unwrap_err();
    assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
    assert!(err.to_string().contains("--glp "));
}

#[test]
fn reject_dangling_results_and_unsupported_media_even_alongside_text() {
    let call = json!({"role":"assistant", "tool_calls":[{
        "type":"function", "id":"a", "function":{"name":"read", "arguments":"{}"}
    }]});
    let user = json!({"role":"user", "content":"continue"});
    let result = json!({"role":"tool", "tool_call_id":"a", "content":"data"});
    for messages in [
        json!([call]),
        json!([result]),
        json!([call, user, result]),
        json!([call, result, result]),
    ] {
        let mut chat: Chat =
            serde_json::from_str(&json!({"messages":messages}).to_string()).unwrap();
        assert!(chat.prepare_completion(0.9, true).is_err());
    }
    for message in [
        json!({"role":"assistant", "content":"hello", "audio":{"id":"x"}}),
        json!({"role":"user", "content":[{"type":"text","text":"look"},{"type":"video_url"}]}),
    ] {
        let chat: Chat = serde_json::from_str(&json!({"messages":[message]}).to_string()).unwrap();
        assert!(chat.image_urls(8).unwrap().is_none());
    }
}

/// Replay B2 IDs through the actual request/selection/parser path. The scores
/// isolate protocol support, not graph quality; the HTTP consumer uses G2.
#[test]
#[ignore = "requires authenticated H tokenizer assets, no Metal"]
fn inkling_protocol_b2_channels_and_parallel_truncation() -> Result<()> {
    let source = PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let vocab = Vocabulary::new(InklingTokenizer::load(&source)?)?;
    let f: Value = serde_json::from_str(include_str!(
        "../../../../scripts/fixtures/adr070-render-oracle.json"
    ))?;
    let prepare = |body: Value| {
        request::prepare(
            &serde_json::to_vec(&body).unwrap(),
            8192,
            &Defaults::default(),
            &vocab,
            &Default::default(),
        )
    };
    let ids = |key: &Value| serde_json::from_value::<Vec<u32>>(key.clone()).unwrap();
    for (name, expected) in f["effort"].as_object().unwrap() {
        if name.starts_with("R:") {
            continue;
        }
        let mut body = json!({"model":ALIAS,"messages":[{"role":"user","content":"Hi"}]});
        if name != "absent" {
            let raw = name.trim_start_matches("H:");
            let value = raw.parse::<f64>().map_or_else(|_| json!(raw), |n| json!(n));
            body["reasoning"] = json!({"effort":value});
        }
        assert_eq!(prepare(body).unwrap().prompt, ids(expected), "{name}");
    }
    let history = json!({"model":REPO, "messages":f["messages"], "tools":f["tools"],
                         "temperature":0, "parallel_tool_calls":true});
    let req = prepare(history.clone()).unwrap();
    let multiple = ids(&f["multiple"]["ids"]);
    let expected = [ids(&f["prompt"]), multiple.clone(), ids(&f["bridge"])].concat();
    assert_eq!(req.prompt, expected);
    let mut disabled = history.clone();
    disabled["tool_choice"] = json!("none");
    let disabled = prepare(disabled).unwrap();
    assert!(disabled.constraints.tools.is_empty());
    assert_eq!(disabled.prior_calls, req.prior_calls);
    assert_ne!(disabled.prompt, expected); // no tool declaration in this prefix
    let mut bad = history.clone();
    bad["messages"][4]["tool_call_id"] = json!("b");
    assert_eq!(prepare(bad).err().unwrap().status, 400);
    let mut bad = history.clone();
    bad["messages"][2]["tool_calls"][0]["function"]["arguments"] = json!(r#"{"x":0,"x":1}"#);
    assert_eq!(prepare(bad).err().unwrap().status, 400);
    let mut bad = history.clone();
    bad["tool_choice"] = json!({"type":"function","function":{"name":"other"}});
    assert_eq!(prepare(bad).err().unwrap().status, 400);

    let spans = ids(&f["multiple"]["counts"]);
    let count = |slice: &[u32]| slice.iter().sum::<u32>() as usize;
    let prelude = &multiple[..count(&spans[..2])];
    let stat = &multiple[count(&spans[..3])..count(&spans[..4])];
    let sequence = [prelude, stat, stat, &[EOS]].concat();
    let mut scores = vec![-10.; TOKENS as usize];
    let illegal_text = vocab.tokenizer.ordinary("X")?[0];
    for (truncate, constrained) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut body = history.clone();
        if constrained {
            body["grammar"] = json!(r#"root ::= "On it.""#);
        }
        if truncate {
            body["max_tokens"] = json!(sequence.len() - 2);
        }
        let mut req = prepare(body).unwrap();
        assert_eq!(req.prompt, expected);
        let mut decoder = decode::Decode::new(&req, &vocab);
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut completed = Vec::new();
        let mut finish = None;
        for (position, &id) in sequence.iter().enumerate() {
            scores.fill(-10.);
            scores[id as usize] = 10.;
            if constrained && position == spans[0] as usize + 2 {
                // A higher scoring illegal byte must lose in TEXT. The
                // same grammar must not constrain THINK or either call.
                scores[illegal_text as usize] = 20.;
            }
            let (selected, terminal) = decoder.step(&mut req, &mut scores, |event| {
                match event {
                    GenerationEvent::Delta {
                        kind: DeltaKind::Content,
                        text: delta,
                    } => text.push_str(&delta),
                    GenerationEvent::Delta {
                        kind: DeltaKind::Reasoning,
                        text,
                    } => reasoning.push_str(&text),
                    GenerationEvent::ToolCallDelta {
                        index,
                        id: Some(call_id),
                        name: Some(name),
                        arguments: None,
                        ..
                    } => {
                        assert_eq!(id, CALL);
                        assert_eq!(index, calls.len());
                        assert_eq!(name, "stat");
                        if index == 1 {
                            assert_eq!(completed, [0]);
                        }
                        calls.push(call_id);
                    }
                    GenerationEvent::ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments: Some(args),
                        ..
                    } => {
                        assert_eq!(id, END);
                        assert_eq!(index, completed.len());
                        assert_eq!(
                            serde_json::from_str::<Value>(&args).unwrap(),
                            json!({"path":"a.rs"})
                        );
                        completed.push(index);
                    }
                    _ => panic!("unexpected decoder event"),
                }
                Ok(())
            })?;
            assert_eq!(selected, id);
            if terminal.is_some() {
                finish = terminal;
                break;
            }
        }
        assert_eq!(reasoning, "Check ᚠ");
        assert_eq!(text, "On it.");
        assert_eq!(decoder.reasoning, spans[0] as usize - 3);
        assert_eq!(calls, ["functions.stat:2", "functions.stat:3"]);
        if truncate {
            assert_eq!(finish, Some("length"));
            assert_eq!(completed, [0]);
        } else {
            assert_eq!(finish, Some("tool_calls"));
            assert_eq!(completed, [0, 1]);
        }
    }
    for effort in ["none", "minimal"] {
        let mut body = history.clone();
        body["reasoning_effort"] = json!(effort);
        let mut req = prepare(body).unwrap();
        let mut decoder = decode::Decode::new(&req, &vocab);
        let mut calls = Vec::new();
        let mut finish = None;
        let empty = [prelude[0], THINK, END];
        let expected = [empty.as_slice(), stat, &[EOS]].concat();
        for (i, &id) in expected.iter().enumerate() {
            scores.fill(-10.);
            scores[id as usize] = 10.;
            if i == 2 {
                scores[prelude[2] as usize] = 20.; // no thought payload
            } else if i == 4 {
                scores[THINK as usize] = 20.; // no second frame
            }
            let (selected, stop) = decoder.step(&mut req, &mut scores, |event| {
                match event {
                    GenerationEvent::ToolCallDelta {
                        name: Some(name), ..
                    } => calls.push(name),
                    GenerationEvent::ToolCallDelta {
                        name: None,
                        arguments: Some(args),
                        ..
                    } => assert_eq!(
                        serde_json::from_str::<Value>(&args).unwrap(),
                        json!({"path":"a.rs"})
                    ),
                    _ => panic!("unexpected output from an empty thinking span"),
                }
                Ok(())
            })?;
            assert_eq!(selected, id);
            finish = stop;
        }
        assert_eq!(calls, ["stat"]);
        assert_eq!(finish, Some("tool_calls"));
        assert_eq!(decoder.reasoning, 0);
        assert_eq!(decoder.generated, expected[..expected.len() - 1]);
    }
    let mut body = history;
    body["thinking_token_budget"] = json!(1);
    let mut req = prepare(body).unwrap();
    let mut decoder = decode::Decode::new(&req, &vocab);
    assert_eq!(prelude[1], THINK);
    for &id in &prelude[..4] {
        scores.fill(-10.);
        scores[id as usize] = 10.;
        let (selected, _) = decoder.step(&mut req, &mut scores, |_| Ok(()))?;
        assert_eq!(
            selected,
            if decoder.generated.len() == 4 {
                END
            } else {
                id
            }
        );
    }
    assert_eq!(decoder.reasoning, 1);
    Ok(())
}

#[tokio::test]
async fn fatal_fanout_retires_admission_without_waiting_for_a_saturated_stream() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    use tokio::time::{timeout, Duration};
    let outstanding = Arc::new(AtomicUsize::new(0));
    let (queue, jobs) = mpsc::channel(3);
    let held = queue.try_reserve().unwrap();
    let (stream, rx) = Delivery::new(Instant::now(), 0, outstanding.clone());
    let (unary_job, unary_rx) = Delivery::new(Instant::now(), 0, outstanding.clone());
    let delta = || GenerationEvent::Delta {
        kind: DeltaKind::Content,
        text: "piece".to_owned(),
    };
    for _ in 0..32 {
        stream.delta(delta())?;
    }
    assert!(stream.delta(delta()).is_err());
    queue.try_send(stream).unwrap();
    queue.try_send(unary_job).unwrap();
    assert!(probe(&queue, 8192, true, true).is_ok());
    let reload = AtomicBool::new(true);
    let (stop, wait) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        wait.await.unwrap();
        Ok(())
    });
    let retire = native::supervise(
        jobs,
        Err(anyhow::anyhow!("injected fatal queue error")),
        server,
        &reload,
    );
    let metrics = Arc::new(ServerMetrics::default());
    let client = async {
        queue.closed().await;
        let (late, late_rx) = Delivery::new(Instant::now(), 0, outstanding.clone());
        held.send(late);
        let err = unary(late_rx, "late".into(), ALIAS.into(), 0, None, &metrics)
            .await
            .unwrap_err();
        assert_eq!(err.status, 503);
        assert_eq!(outstanding.load(Relaxed), 0);
        assert!(matches!(
            queue.try_reserve(),
            Err(mpsc::error::TrySendError::Closed(_))
        ));
        let err = probe(&queue, 8192, true, true).unwrap_err();
        assert_eq!(err.status, 503);
        assert_eq!(err.error.code.as_deref(), Some("engine_failed"));
        let health = probe(&queue, 8192, true, false).unwrap();
        assert_eq!(health.0["ready"], false);
        assert!(health.0["model"].is_null());
        assert_eq!(health.into_response().status(), 200);
        let error = unary(unary_rx, "unary".into(), ALIAS.into(), 0, None, &metrics)
            .await
            .unwrap_err();
        assert_eq!(error.status, 503);
        // Only start draining the saturated reader after its peer has failed.
        let response = generation_events_to_sse_with_metrics(
            rx,
            "stream".into(),
            ALIAS.into(),
            0,
            SseStreamOptions::default(),
            metrics.clone(),
        )
        .into_response();
        let wire = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        let text = std::str::from_utf8(&wire).unwrap();
        assert_eq!(text.matches("\"finish_reason\":\"error\"").count(), 1);
        assert_eq!(text.matches("[DONE]").count(), 1);
        assert_eq!(metrics.chat_completions_completed.load(Relaxed), 0);
        stop.send(()).unwrap();
    };
    let (failure, ()) = timeout(Duration::from_secs(3), async {
        tokio::join!(retire, client)
    })
    .await?;
    assert_eq!(
        failure.unwrap_err().to_string(),
        "injected fatal queue error"
    );
    Ok(())
}

#[tokio::test]
async fn timeout_includes_queue_wait_and_preserves_terminal_capacity() {
    use std::time::Duration;
    let (reply, mut rx) = Delivery::new(Instant::now() - Duration::from_secs(3), 2, Arc::default());
    assert!(reply.cancelled());
    reply.cancel();
    assert!(
        matches!(rx.recv().await,Some(GenerationEvent::Error(reason)) if reason.contains("timed out"))
    );
    let (reply, mut rx) = Delivery::new(Instant::now(), 0, Arc::default());
    for _ in 0..32 {
        reply
            .delta(GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text: "a".into(),
            })
            .unwrap();
    }
    reply.cancel();
    drop(reply);
    for _ in 0..32 {
        assert!(matches!(
            rx.recv().await,
            Some(GenerationEvent::Delta { .. })
        ));
    }
    assert!(
        matches!(rx.recv().await,Some(GenerationEvent::Error(reason)) if reason.contains("stopping"))
    );
    assert!(rx.recv().await.is_none());
}

#[tokio::test]
#[ignore = "requires authenticated H tokenizer assets, no Metal"]
async fn inkling_bound_triggers_and_retired_masks() -> Result<()> {
    use crate::core::inkling_encoding::{ASSISTANT, TEXT};
    let source = PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let vocab = Vocabulary::new(InklingTokenizer::load(&source)?)?;
    let token = |s: &str| vocab.tokenizer.ordinary(s).unwrap()[0];
    let (x, y, z) = (token("X"), token("Y"), token("Z"));
    let prepare = |fields: Value| {
        let mut body = json!({"model":ALIAS,"messages":[{"role":"user","content":"Letters"}],"temperature":0.7,"reasoning_effort":"none"});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        request::prepare(
            &serde_json::to_vec(&body).unwrap(),
            128,
            &Defaults::default(),
            &vocab,
            &Default::default(),
        )
    };
    for id in [token("\0"), END, EOS, TOKENS, i32::MAX as u32, u32::MAX] {
        for raw in [
            format!("root ::= <[{id}]>"),
            format!("root ::= !<[{x},{id}]>"),
        ] {
            assert_eq!(prepare(json!({"grammar":raw})).err().unwrap().status, 400);
        }
        let err=prepare(json!({"grammar":"root ::= \"X\"","grammar_lazy":true,"grammar_triggers":[{"type":0,"token":id,"value":"ignored"}]})).err().unwrap();
        assert_eq!(err.status, 400);
        // The token-trigger wire type is signed; larger values must be
        // rejected in the body before model-bound validation can run.
        if id > i32::MAX as u32 {
            assert_eq!(err.error.param.as_deref(), Some("body"));
            assert!(err.error.message.contains("i32"), "{err:?}");
            continue;
        }
        assert_eq!(err.error.param.as_deref(), Some("grammar_triggers"));
        assert!(
            err.error.message.contains("outside the model vocabulary"),
            "{err:?}"
        );
    }
    let mut worker = decode::MaskWorker::default();
    let mut logits = vec![0.; TOKENS as usize];
    // Drop a request after sending its next mask, then take the opposite
    // branch on the same lane. No receiver, prefix or draw may cross jobs.
    for cancel in [true, false] {
        let tail = if cancel { z } else { y };
        let mut req = prepare(
            json!({"grammar":format!("root ::= <[{x}]> <[{tail}]>"),"grammar_lazy":true,
            "preserved_tokens":["X"],"grammar_triggers":[{"type":1,"value":"X"}]}),
        )
        .unwrap();
        let mut decoder = decode::Decode::new(&req, &vocab);
        let mut text = String::new();
        for id in [ASSISTANT, TEXT, z, x, tail, END, EOS] {
            logits.fill(-100.);
            logits[id as usize] = 100.;
            if id == tail && !cancel {
                logits[z as usize] = 200.;
            }
            decoder.wait_mask()?;
            let (selected, finish) = decoder.step(&mut req, &mut logits, |event| {
                if let GenerationEvent::Delta {
                    kind: DeltaKind::Content,
                    text: piece,
                } = event
                {
                    text.push_str(&piece);
                }
                Ok(())
            })?;
            assert_eq!(selected, id);
            assert_eq!(finish, (id == EOS).then_some("stop"));
            if finish.is_none() {
                decoder.prepare_mask(&req, &mut worker, true)?;
            }
            if cancel && id == x {
                break;
            }
        }
        assert_eq!(text, if cancel { "ZX" } else { "ZXY" });
    }
    // Failed trigger replay must not emit even a single offending byte.
    let mut req=prepare(json!({"grammar":"root ::= \"Y\"","grammar_lazy":true,"grammar_triggers":[{"type":0,"value":"ignored","token":x}]})).unwrap();
    let mut decoder = decode::Decode::new(&req, &vocab);
    for id in [ASSISTANT, TEXT, x] {
        logits.fill(-100.);
        logits[id as usize] = 100.;
        let result = decoder.step(&mut req, &mut logits, |_| {
            panic!("rejected trigger escaped")
        });
        assert_eq!(result.is_err(), id == x);
    }
    assert_eq!(decoder.generated, [ASSISTANT, TEXT]);

    // A regex can reach back across token boundaries. Test the actual wire,
    // including a successful release and END with no matching marker.
    for (rule, suffix, expected) in [
        ("Z", &[x, y][..], None),
        ("XY", &[x, y, END, EOS][..], Some("XY")),
        ("Z", &[x, END, EOS][..], Some("X")),
    ] {
        let mut req = prepare(
            json!({"grammar":format!("root ::= \"{rule}\""),"grammar_lazy":true,
            "grammar_triggers":[{"type":2,"value":"XY"}]}),
        )
        .unwrap();
        let seed = req.sampling.seed.expect("request-owned draw key");
        let mut decoder = decode::Decode::new(&req, &vocab);
        let (delivery, rx) = Delivery::new(Instant::now(), 0, Arc::default());
        for id in [ASSISTANT, TEXT].into_iter().chain(suffix.iter().copied()) {
            logits.fill(f32::NEG_INFINITY);
            logits[id as usize] = 1.;
            let step = decoder.step(&mut req, &mut logits, |event| delivery.delta(event));
            if id == y && expected.is_none() {
                assert!(step.is_err());
                assert_eq!(
                    (req.sampling.seed, decoder.generated.as_slice()),
                    (Some(seed), [ASSISTANT, TEXT, x].as_slice())
                );
                delivery
                    .tx
                    .try_send(GenerationEvent::Error("replay rejected".into()))
                    .unwrap();
            } else {
                let (selected, finish) = step?;
                assert_eq!(selected, id);
                if let Some(finish_reason) = finish {
                    delivery
                        .tx
                        .try_send(GenerationEvent::Done {
                            finish_reason,
                            prompt_tokens: req.prompt.len(),
                            completion_tokens: decoder.generated.len(),
                            stats: Default::default(),
                        })
                        .unwrap();
                }
            }
        }
        drop(delivery);
        let response = generation_events_to_sse_with_metrics(
            rx,
            "lazy".into(),
            ALIAS.into(),
            0,
            SseStreamOptions::default(),
            Arc::default(),
        )
        .into_response();
        let wire = axum::body::to_bytes(response.into_body(), 65536).await?;
        let wire = std::str::from_utf8(&wire)?;
        assert_eq!(wire.matches("[DONE]").count(), 1);
        let mut emitted = String::new();
        for data in wire
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
        {
            let packet: Value = serde_json::from_str(data)?;
            if let Some(text) = packet["choices"][0]["delta"]["content"].as_str() {
                emitted.push_str(text);
            }
        }
        // The shared SSE error terminal carries its reason as delta.content.
        // No earlier marker byte may precede it, even in a separate delta.
        assert_eq!(emitted, expected.unwrap_or("replay rejected"));
        assert_eq!(
            wire.contains("\"finish_reason\":\"error\""),
            expected.is_none()
        );
    }

    Ok(())
}
