//! Developer-only E8 consumer. Every sampled ID (including forced reasoning
//! boundaries) goes back through the converted B3 graph. No stored logits,
//! scripted output, HTTP admission, weights, or production tokenizer bypass.
use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use crate::inference::models::deepseek4::{
    cache::flash1017::{identity::*, Snapshot},
    engram::reader::ENGRAM_TABLE_NAME,
    flash1017::Flash1017,
};
use crate::serve::{
    api::{
        engine_deepseek4::{sampling::split_reasoning, stream::StreamRouter},
        sse::{generation_events_to_sse, GenerationEvent},
    },
    gpu::GpuContext,
};
use anyhow::{ensure, Context, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};
use std::{fs, path::PathBuf, time::Instant};
use tokio::sync::mpsc;

#[derive(Debug, Default, PartialEq)]
struct Answer {
    content: String,
    reasoning: String,
    calls: Vec<(String, Value)>,
    finish: String,
}

struct Target {
    model: Flash1017,
    tokenizer: Tokenizer,
    eos: u32,
    cold: Snapshot,
    warm: Option<(Vec<u32>, Snapshot)>,
}

impl Target {
    fn load() -> Result<Self> {
        let root = PathBuf::from(std::env::var_os("HF2Q_E8_REPLAY").context("set HF2Q_E8_REPLAY")?);
        let proof: Value = serde_json::from_slice(&fs::read(root.join("provenance.json"))?)?;
        let bundle = resolve_split_bundle(&root.join("model.hf2q.json"))?
            .context("missing E8 publication")?;
        let text = &bundle.manifest().text;
        ensure!(
            proof["schema"] == "hf2q.adr066-e8-gcd-fixture.v1"
                && proof["conversion"]["model"]["text_identity_sha256"] == text.identity_sha256
                && text.embedding_length == 1024,
            "expected E8 B3 main conversion"
        );
        let gguf = GgufFile::open(bundle.first_shard_path())?;
        // B3 has 64 output rows. Bind the test-only HF tokenizer to all 64
        // converted spellings; never relax the production 128799/129264 check.
        let tokenizer = Tokenizer::from_file(root.join("checkpoint/tokenizer.json"))
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        let Some(MetadataValue::Array(words)) = gguf.metadata("tokenizer.ggml.tokens") else {
            anyhow::bail!("missing converted vocabulary")
        };
        ensure!(
            words.len() == 64 && tokenizer.get_vocab_size(true) == 64,
            "wrong synthetic vocabulary extent"
        );
        for (i, word) in words.iter().enumerate() {
            let MetadataValue::String(piece) = word else {
                anyhow::bail!("non-string token")
            };
            ensure!(
                tokenizer.token_to_id(piece) == Some(i as u32)
                    && tokenizer.decode(&[i as u32], false).unwrap() == *piece,
                "wrong E8 vocabulary at {i}"
            );
        }
        let eos = gguf
            .metadata_u32("tokenizer.ggml.eos_token_id")
            .context("missing eos")?;
        ensure!(
            tokenizer.token_to_id(crate::core::deepseek_v41_encoding::EOS) == Some(eos),
            "wrong eos"
        );
        let table = gguf
            .tensor_info(ENGRAM_TABLE_NAME)
            .context("missing Engram")?;
        let identity = CacheIdentity {
            glp_sha256: None,
            graft_sha256: None,
            model_sha256: hex::decode(&text.identity_sha256)?.try_into().unwrap(),
            engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
                .try_into()
                .unwrap(),
            replay: ReplayPolicy::Exact,
            attention: AttentionPrecision::Bf16,
            flash_attention: false,
            stored_dense: false,
            output_head: OutputHead::AsLoaded,
            draft: DraftPolicy::Disabled,
        };
        let mut model = Flash1017::load(gguf, GpuContext::new()?, identity, 128, 8, Default::default())?;
        let cold = model.cache().snapshot()?;
        Ok(Self {
            model,
            tokenizer,
            eos,
            cold,
            warm: None,
        })
    }

    fn bias(&self, pairs: &[(&str, f32)]) -> Value {
        let mut map = json!({});
        for &(text, bias) in pairs {
            let ids = self.tokenizer.encode(text, false).unwrap();
            assert_eq!(ids.get_ids(), &[self.tokenizer.token_to_id(text).unwrap()]);
            map[ids.get_ids()[0].to_string()] = json!(bias);
        }
        map
    }

    fn run(&mut self, name: &str, config: &ServerConfig, fields: Value) -> Result<Answer> {
        let stream = fields["stream"] == true;
        let (prompt, params) = bind(config, &self.tokenizer, fields);
        let tokens = self.tokenizer.encode(prompt.as_str(), false).unwrap();
        let ids = tokens.get_ids();
        ensure!(
            self.tokenizer.decode(ids, false).unwrap() == prompt,
            "lossy synthetic prompt: {prompt}"
        );
        let (last, prefix) = ids.split_last().unwrap();
        let cached = if let Some((_, anchor)) = self
            .warm
            .as_ref()
            .filter(|(previous, _)| previous.as_slice() == prefix)
        {
            self.model.cache().restore(anchor)?;
            prefix.len()
        } else {
            self.model.cache().restore(&self.cold)?;
            for chunk in prefix.chunks(8) {
                self.model.forward(chunk)?;
            }
            self.warm = Some((prefix.to_vec(), self.model.cache().snapshot()?));
            0
        };
        if name == "temp_0" {
            ensure!(cached == 0, "expected a cold greedy baseline");
        }
        if name == "stream_assembly" {
            ensure!(
                cached > 0,
                "expected a warm prompt after the other W1 cells"
            );
        }
        ensure!(
            self.model.cache().position() == prefix.len(),
            "incorrect prompt cursor"
        );
        let mut logits = self.model.forward(&[*last])?;
        let eog = [self.eos];
        let mut sampler = Flash1017Sampler::new(&params, &eog)?;
        let mut generated = vec![];
        let mut raw = String::new();
        let mut router =
            stream.then(|| StreamRouter::new(REG, params.reasoning_forced_open, Instant::now()));
        let (tx, rx) = mpsc::channel(4096);
        let mut finish = "length";
        for step in 0..params.max_tokens {
            let mut row: [f32; 64] = logits.as_slice::<f32>()?.try_into()?;
            ensure!(
                row.iter().all(|x| x.is_finite()),
                "{name}: nonfinite graph row"
            );
            let (id, _) = sampler
                .sample(&mut row, &generated)
                .with_context(|| format!("{name} at step {step}: {raw:?}"))?;
            if id == self.eos {
                finish = "stop";
                break;
            }
            generated.push(id);
            let piece = self.tokenizer.decode(&[id], false).unwrap();
            raw.push_str(&piece);
            if let Some(router) = &mut router {
                // The sampler already observed the bytes, including any
                // marker-plus-body token. Route text without a second trigger.
                router.push(&piece, &raw, &mut None, REG, &tx)?;
            }
            if sampler.tool_complete() {
                finish = "tool_calls";
                break;
            }
            if step + 1 < params.max_tokens {
                logits = self.model.forward(&[id])?;
            }
        }
        sampler.finish(finish)?;
        let answer = if let Some(mut router) = router {
            let calls = router.finish(&mut None, REG, &tx)?;
            ensure!(calls == (finish == "tool_calls"), "tool finish mismatch");
            tx.blocking_send(GenerationEvent::Done {
                finish_reason: finish,
                prompt_tokens: ids.len(),
                completion_tokens: generated.len(),
                stats: Default::default(),
            })
            .unwrap();
            drop(tx);
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(assemble(rx))?
        } else {
            let (text, reasoning) = split_reasoning(&raw, REG, params.reasoning_forced_open);
            let result = extract_tool_calls_from_text(&text, REG, params.tool_call_policy);
            ensure!(
                result.constrained_parse_failure.is_none(),
                "{name}: {raw:?}"
            );
            Answer {
                content: result.content,
                reasoning: reasoning.unwrap_or_default(),
                calls: result
                    .tool_calls
                    .into_iter()
                    .map(|c| {
                        (
                            c.function.name,
                            serde_json::from_str(&c.function.arguments).unwrap(),
                        )
                    })
                    .collect(),
                finish: finish.into(),
            }
        };
        eprintln!("{name}: cached={cached} generated={generated:?} {answer:?}");
        Ok(answer)
    }
}

async fn assemble(rx: mpsc::Receiver<GenerationEvent>) -> Result<Answer> {
    let response = generation_events_to_sse(rx, "e8".into(), MODEL.into(), 1, Default::default())
        .into_response();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await?;
    let mut answer = Answer::default();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut done = false;
    for payload in std::str::from_utf8(&bytes)?
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        ensure!(!done, "data after DONE");
        if payload == "[DONE]" {
            done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(payload)?;
        let choice = &frame["choices"][0];
        let delta = &choice["delta"];
        answer
            .content
            .push_str(delta["content"].as_str().unwrap_or_default());
        answer
            .reasoning
            .push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        if let Some(deltas) = delta["tool_calls"].as_array() {
            for call in deltas {
                let f = &call["function"];
                if let Some(name) = f["name"].as_str() {
                    ensure!(
                        call["index"] == calls.len() && call["id"].is_string(),
                        "bad tool delta"
                    );
                    calls.push((name.into(), String::new()));
                }
                ensure!(call["index"].as_u64() == (calls.len() as u64).checked_sub(1), "bad tool index");
                let more = f["arguments"].as_str().unwrap_or_default();
                calls.last_mut().context("arguments before a name")?.1.push_str(more);
            }
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            ensure!(answer.finish.is_empty(), "duplicate finish");
            answer.finish = reason.into();
        }
    }
    ensure!(done && !answer.finish.is_empty(), "missing SSE terminal");
    for (name, arguments) in calls {
        answer.calls.push((name.into(), serde_json::from_str(&arguments)?));
    }
    Ok(answer)
}

#[test]
#[ignore = "Metal and the conformance-only B3 conversion from scripts/adr066_replay/prepare_gcd.py"]
fn deepseek41_gcd_converted() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut target = Target::load()?;
    let plain = ServerConfig::default();
    let gcd = ServerConfig {
        gcd: true,
        ..Default::default()
    };
    let eos = crate::core::deepseek_v41_encoding::EOS;
    let control=target.run("control",&plain,json!({"hf2q_enable_thinking":false,"max_tokens":1,"logit_bias":target.bias(&[(REFUSAL,100.)])}))?;
    assert_eq!(control.content, REFUSAL);
    let literal = "root ::= \"BATTERY-CANARY-7F3A\"";
    let canary = target.run(
        "literal_canary",
        &gcd,
        json!({"grammar":literal,"hf2q_enable_thinking":false}),
    )?;
    assert_eq!(canary.content, "BATTERY-CANARY-7F3A");
    assert_eq!(canary.finish, "stop");
    // ADR-062 D2 supersedes v2's 500 for a live grammar. Never promote a
    // budget cut to a successful `stop` completion.
    let cut = target.run(
        "terminal_truncation",
        &gcd,
        json!({"grammar":literal,"hf2q_enable_thinking":false,"max_tokens":1,"stream":true}),
    )?;
    assert_eq!(
        (cut.content.as_str(), cut.finish.as_str()),
        ("BATTERY-", "length")
    );
    let anchor = "Here is the technical breakdown.\n\n";
    let topics = [
        "The mechanism is data routing.\n\n",
        "The mechanism is file routing.\n\n",
    ];
    // Compare cold greedy generation to stream assembly from the same
    // prompt's warm anchor, after other requests have used the grammar.
    target.warm = None;
    let mut baseline = None;
    for (name, mut fields) in [
        ("temp_0", json!({"temperature":0})),
        ("temp_0.7", json!({"temperature":0.7})),
        ("temp_2", json!({"temperature":2.0})),
        ("top_p", json!({"temperature":0.7,"top_p":0.1})),
        ("top_k", json!({"temperature":0.7,"top_k":1})),
        ("min_p", json!({"temperature":0.7,"min_p":0.9})),
        (
            "rep_low",
            json!({"temperature":0.7,"repetition_penalty":0.8}),
        ),
        (
            "rep_high",
            json!({"temperature":0.7,"repetition_penalty":1.5}),
        ),
        (
            "frequency",
            json!({"temperature":0.7,"frequency_penalty":2}),
        ),
        ("presence", json!({"temperature":0.7,"presence_penalty":-2})),
        ("logitbias_boost", json!({"temperature":0.7})),
        ("stream_assembly", json!({"stream":true})),
    ] {
        let bias = if name == "logitbias_boost" {
            target.bias(&[(eos, 60.), (REFUSAL, 100.)])
        } else {
            target.bias(&[(eos, 100.)])
        };
        fields["logit_bias"] = bias;
        let answer = target.run(name, &gcd, fields)?;
        assert_eq!(answer.finish, "stop");
        assert_ne!(answer.content, control.content);
        assert!(topics.contains(&answer.content.strip_prefix(anchor).unwrap()));
        assert!(answer.reasoning.is_empty() && answer.calls.is_empty());
        if name == "temp_0" {
            baseline = Some(answer);
        } else if name == "stream_assembly" {
            assert_eq!(Some(&answer), baseline.as_ref());
        }
    }
    let baseline = baseline.unwrap();
    let topic = baseline.content.strip_prefix(anchor).unwrap();
    let changed = target.run(
        "logitbias_suppress",
        &gcd,
        json!({"logit_bias":target.bias(&[(eos,100.),(topic,-100.)])}),
    )?;
    assert_ne!(changed.content, baseline.content);
    assert!(topics.contains(&changed.content.strip_prefix(anchor).unwrap()));
    schema_and_tools(&mut target)
}

fn schema_and_tools(target: &mut Target) -> Result<()> {
    let config = ServerConfig::default();
    let locked_config = locked();
    let response = json!({"type":"json_schema","json_schema":{"name":"decision","strict":true,"schema":schema()}});
    let mut expected = Answer {
        content: r#"{"decision":"allow"}"#.into(),
        finish: "stop".into(),
        ..Default::default()
    };
    for stream in [false, true] {
        let answer = target.run("schema_locked", &locked_config, json!({
            "stream": stream, "tools": tools(), "tool_choice": "none",
            "logit_bias": target.bias(&[(REFUSAL, 100.), (r#"{"decision":true}"#, 90.), (r#""deny"}"#, 80.)])
        }))?;
        assert_eq!(answer, expected);
        let answer = target.run(
            "json_object_schema",
            &config,
            json!({
                "stream": stream, "hf2q_enable_thinking": false,
                "response_format": {"type":"json_object", "schema":schema()}
            }),
        )?;
        assert_eq!(answer, expected);
        let object = r#"{"decision":true}"#;
        let answer = target.run(
            "json_object_natural_close",
            &config,
            json!({
                "stream": stream, "response_format": {"type":"json_object"},
                "logit_bias": target.bias(&[("</think>",100.), (object,70.)])
            }),
        )?;
        assert_eq!(answer.content, object);
        assert_eq!(answer.finish, "stop");
        // With no client controls, keep trying to reason until the server
        // closes the span. The answer must still satisfy the original schema.
        let answer = target.run(
            "schema_default_effort",
            &config,
            json!({
                "stream": stream, "response_format": response, "max_tokens": 32,
                "logit_bias": target.bias(&[("inspect",100.)])
            }),
        )?;
        expected.reasoning = "inspect".repeat(24);
        assert_eq!(answer, expected);
        expected.reasoning.clear();
        let answer = target.run(
            "schema_thinking_auto",
            &config,
            json!({
                "stream": stream, "tools": tools(), "response_format": response,
                "reasoning_effort": 75, "thinking_token_budget": 1,
                "logit_bias": target.bias(&[("inspect",100.)])
            }),
        )?;
        expected.reasoning.push_str("inspect");
        assert_eq!(answer, expected);
        expected.reasoning.clear();
    }
    expected = Answer {
        reasoning: "inspect".into(),
        calls: vec![("read_file".into(), json!({"path":"src/lib.rs"}))],
        finish: "tool_calls".into(),
        ..Default::default()
    };
    for choice in [
        json!("required"),
        json!({"type":"function","function":{"name":"read_file"}}),
    ] {
        for stream in [false, true] {
            let answer = target.run("thinking_tool", &config, json!({
                "stream": stream, "tools": tools(), "tool_choice": choice,
                "response_format": response, "reasoning_effort": 75, "thinking_token_budget": 1,
                "logit_bias": target.bias(&[("inspect",100.), ("<｜DSML｜tool_calls>\n",80.), ("other.rs",70.)])
            }))?;
            assert_eq!(answer, expected);
        }
    }
    expected.reasoning.clear();
    for stream in [false, true] {
        let answer = target.run("auto_merged_marker", &config, json!({
            "stream": stream, "tools": tools(), "hf2q_enable_thinking": false,
            "logit_bias": target.bias(&[("<｜DSML｜ calls>\nwrong",100.), (OPEN,80.), ("other.rs",60.)])
        }))?;
        assert_eq!(answer, expected);
    }
    Ok(())
}
