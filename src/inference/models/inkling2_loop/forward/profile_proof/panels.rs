//! Authenticate whole input streams with S1 before opening any target.
use super::*;
use crate::core::inkling_encoding::{
    ImageSize, InklingTokenizer, Message, ASSISTANT, END, EOS, TEXT,
};
use crate::serve::api::inkling::{GreedyControl, PanelRequest};
use base64::{engine::general_purpose::STANDARD, Engine};
use profile::digest;
use serde::Deserialize;
use sha2::{Digest, Sha256};

mod capture;

struct Case {
    ids: Tokens,
    receipt: Value,
    request: PanelRequest,
    keys: Vec<String>,
}

#[derive(Deserialize)]
struct Tokens {
    row: usize,
    prompt_ids: Vec<u32>,
    answer_ids: Vec<u32>,
}

fn media(
    request: &Value,
    record: &Value,
    prepared: &PanelRequest,
) -> Result<(Vec<ImageSize>, Vec<String>)> {
    let content = &request["messages"][0]["content"];
    if content.is_string() {
        ensure!(
            record.get("images").is_none() && prepared.images().len() == 0,
            "missing media"
        );
        return Ok((Vec::new(), Vec::new()));
    }
    let parts = content.as_array().context("expected multimodal content")?;
    let images = record["images"]
        .as_array()
        .context("missing image bindings")?;
    ensure!(
        parts.len() == images.len() + 1
            && prepared.images().len() == images.len()
            && matches!(images.len(), 1 | 2),
        "bad image count"
    );
    let mut sizes = Vec::new();
    let mut keys = Vec::new();
    for ((part, binding), (start, image)) in parts[1..].iter().zip(images).zip(prepared.images()) {
        let data = part["image_url"]["url"]
            .as_str()
            .and_then(|s| s.strip_prefix("data:image/png;base64,"))
            .context("expected inline PNG")?;
        let key = digest(&STANDARD.decode(data)?);
        ensure!(
            binding["sha256"] == key && binding["start"] == start,
            "changed image or offset"
        );
        ensure!(
            (image.width, image.height) == (640, 320) && binding["grid_hw"] == json!([8, 16]),
            "wrong B3 image geometry"
        );
        sizes.push(ImageSize {
            width: image.width as u32,
            height: image.height as u32,
        });
        keys.push(key);
    }
    Ok((sizes, keys))
}

#[test]
#[ignore = "H assets; HF2Q_INKLING_PANEL and independently retained HF2Q_INKLING_PANEL_SHA256"]
fn native_profile_panel() -> Result<()> {
    let (_, cases, _) = read_panel()?;
    let positions: usize = cases
        .iter()
        .map(|case| case.ids.prompt_ids.len() + case.ids.answer_ids.len())
        .sum();
    eprintln!("cases={} positions={positions}", cases.len());
    Ok(())
}

fn read_panel() -> Result<(String, Vec<Case>, GreedyControl)> {
    let decoder = GreedyControl::new(InklingTokenizer::load(&path("HF2Q_INKLING_SOURCE")?)?)?;
    let tok = decoder.tokenizer();
    let root = path("HF2Q_INKLING_PANEL")?;
    let data = read_bounded_regular_nofollow(&root.join("manifest.json"), 1 << 20)?
        .context("missing manifest")?;
    let sha = digest(&data);
    ensure!(
        sha == std::env::var("HF2Q_INKLING_PANEL_SHA256")?,
        "wrong panel"
    );
    let manifest: Value = serde_json::from_slice(&data)?;
    ensure!(
        matches!(
            manifest["schema"].as_str(),
            Some(
                "hf2q.adr070.image-carrier.v1"
                    | "hf2q.adr070.retrieval.inputs.v1"
                    | "hf2q.adr070.coding.inputs.v1"
                    | "hf2q.adr070.tool_bridge.inputs.v1"
            )
        ) && manifest["seal"] == digest(GATES),
        "wrong panel authority"
    );
    let rows = manifest["rows"].as_u64().context("missing row count")? as usize;
    ensure!(rows > 0, "empty panel");
    // Authenticate the three byte streams before parsing any case or compiling a grammar.
    let load = |name: &str| -> Result<Vec<u8>> {
        let bytes = read_bounded_regular_nofollow(&root.join(name), 8 << 20)?
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            manifest["files_sha256"][name] == digest(&bytes)
                && bytes.ends_with(b"\n")
                && bytes.iter().filter(|&&b| b == b'\n').count() == rows,
            "unexpected or changed {name}"
        );
        Ok(bytes)
    };
    let files = [
        load("requests.jsonl")?,
        load("ids.jsonl")?,
        load("receipts.jsonl")?,
    ];
    let [requests, ids, records] = files
        .each_ref()
        .map(|bytes| bytes[..bytes.len() - 1].split(|&b| b == b'\n'));
    let coding = manifest["schema"] == "hf2q.adr070.coding.inputs.v1";
    let bridge = manifest["schema"] == "hf2q.adr070.tool_bridge.inputs.v1";
    let mut cases = Vec::new();
    let mut previous = Vec::new();
    let mut tokens = 0usize;
    for (row, ((wire, raw_ids), raw_record)) in requests.zip(ids).zip(records).enumerate() {
        let ids: Tokens = serde_json::from_slice(raw_ids)?;
        let record: Value = serde_json::from_slice(raw_record)?;
        ensure!(
            row == ids.row
                && record["row"] == row
                && record["request_sha256"] == digest(wire)
                && record["ids_sha256"] == digest(raw_ids),
            "unbound input row {row}"
        );
        let body: Value = serde_json::from_slice(wire)?;
        let context = record["context"].as_u64().context("missing context")? as usize;
        let request = PanelRequest::prepare(&decoder, wire, context, &ids.prompt_ids)?;
        let (sizes, keys) = media(&body, &record, &request)?;
        let prompt = tok.render(&serde_json::from_slice(wire)?, &sizes)?;
        let n = prompt.ids.len();
        ensure!(
            prompt.ids == ids.prompt_ids
                && record["prompt_tokens"] == n
                && (coding
                    || (n >= 128
                        && record["prime_tokens"] == n - 128
                        && (if bridge {
                            record["context"] == 2048 && n + 512 <= 2048
                        } else {
                            record["context"] == n + 512
                        })
                        && body["max_tokens"] == 512))
                && prompt.images.len() == sizes.len(),
            "wrong prompt row {row}"
        );
        for (i, range) in prompt.images.iter().enumerate() {
            let view = &record["images"][i];
            ensure!(
                view["start"] == range.start && view["end"] == range.end,
                "patch offset drift"
            );
        }
        tokens += n;
        let mut prompt = prompt;
        let patches = std::mem::take(&mut prompt.images);
        if coding || bridge {
            ensure!(
                sizes.is_empty()
                    && body["reasoning_effort"] == manifest["effort"]
                    && body["stream"] == manifest["stream"],
                "wrong effort or stream {row}"
            );
            if bridge {
                ensure!(record["panel"] == "tool_bridge", "wrong tool panel");
            } else {
                ensure!(
                    rows == 31
                        && record["panel"] == "coding"
                        && record["context"] == 8192
                        && n + 4096 <= 8192
                        && body["max_completion_tokens"] == 4096
                        && prompt.ids.starts_with(&previous)
                        && record["prime_tokens"] == previous.len(),
                    "wrong coding continuation {row}"
                );
                if row >= 7 {
                    ensure!(record["instance"] == row - 7, "wrong instance");
                }
            }
            previous.clear();
            if coding && row == 6 {
                ensure!(
                    record["expected_assistant"].is_null() && ids.answer_ids.is_empty(),
                    "free-text report cannot use a canned answer"
                );
            } else {
                let call: Message = serde_json::from_value(record["expected_assistant"].clone())?;
                let calls = record["expected_assistant"]["tool_calls"]
                    .as_array()
                    .context("missing tool calls")?
                    .len();
                let before = prompt.call_count();
                let suffix = prompt.bridge(tok, &[call], &[])?;
                ensure!(
                    (calls == 1 || (bridge && calls == 2))
                        && suffix.call_count() == before + calls
                        && suffix.ids == ids.answer_ids,
                    "wrong native tool response {row}"
                );
                if coding && row < 6 {
                    previous.extend_from_slice(&ids.prompt_ids);
                    previous.extend(suffix.ids);
                }
            }
        } else {
            let answer = &record["expected_answer"];
            let text = answer
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| answer.to_string());
            let mut expected = vec![ASSISTANT, TEXT];
            expected.extend(tok.ordinary(&text)?);
            expected.extend([END, EOS]);
            ensure!(ids.answer_ids == expected, "wrong answer row {row}");
        }
        eprintln!(
            "{}",
            json!({"panel":sha,"row":row,"tokens":n,"patches":patches,"request":record["request_sha256"],"ids":record["ids_sha256"]})
        );
        cases.push(Case {
            ids,
            receipt: record,
            request,
            keys,
        });
    }
    ensure!(
        !(coding || bridge) || (tokens >= 4096 && manifest["prompt_tokens"] == tokens),
        "incomplete text workload"
    );
    Ok((sha, cases, decoder))
}
