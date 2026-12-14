use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::LazyLock;
use tiktoken_rs::CoreBPE;

static WIRE: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/qwen4_encoding/wire.json"
    ))
    .unwrap()
});

static SMALL: LazyLock<Qwen4Tokenizer> = LazyLock::new(|| {
    let ranks = WIRE["ranks"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (STANDARD.decode(k).unwrap(), v.as_u64().unwrap() as u32))
        .collect();
    let specials = WIRE["specials"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_u64().unwrap() as u32))
        .collect();
    Qwen4Tokenizer(CoreBPE::new(ranks, specials, WIRE["pattern"].as_str().unwrap()).unwrap())
});

fn compare_wire(tok: &Qwen4Tokenizer) {
    for case in WIRE["prompts"].as_array().unwrap() {
        let request: Chat = serde_json::from_value(case["request"].clone()).unwrap();
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(tok.render(&request).unwrap(), expected, "{}", case["name"]);
    }
    for case in WIRE["responses"].as_array().unwrap() {
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let parsed = tok.parse_assistant(&ids, &[]);
        if case["parsed"].is_null() {
            assert!(parsed.is_err(), "{}", case["name"]);
        } else {
            assert_eq!(json!(parsed.unwrap()), case["parsed"], "{}", case["name"]);
        }
    }
}

#[test]
fn pinned_protocol_ids_and_parse_boundaries() {
    compare_wire(&SMALL);
}

#[test]
fn schema_protects_json_looking_code_and_both_eos_ids_stop() {
    let case = WIRE["responses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "call")
        .unwrap();
    let mut ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
    let tool: Json = serde_json::from_value(json!({"function": {"name":"bash", "parameters": {
        "properties":{"cmd":{"type":"string"},"x":{"type":"integer"}}}}}))
    .unwrap();
    for eos in EOS {
        let pos = ids.iter().position(|id| EOS.contains(id)).unwrap();
        ids[pos] = eos;
        let parsed = SMALL
            .parse_assistant(&ids, std::slice::from_ref(&tool))
            .unwrap();
        assert_eq!(parsed.tool_calls[0].arguments["cmd"], "true");
        assert_eq!(parsed.tool_calls[0].arguments["x"], 3);
        assert_eq!(parsed.tool_calls[1].name, "noop");
    }
    let mut malformed = vec![CALL];
    malformed.extend(
        SMALL
            .ordinary("\n<function=bash>\n<parameter=cmd>\ntrue\n</function>\n")
            .unwrap(),
    );
    malformed.push(END_CALL);
    assert!(SMALL.parse_assistant(&malformed, &[]).is_err());
}

#[test]
fn no_data_can_emit_reserved_ids() {
    for spelling in WIRE["specials"].as_object().unwrap().keys() {
        let ids = SMALL.ordinary(spelling).unwrap();
        assert!(ids.iter().all(|&id| id < BASE));
        assert_eq!(SMALL.decode_bytes(&ids).unwrap(), spelling.as_bytes());
    }
    assert_eq!(SMALL.decode_bytes(&[188]).unwrap(), [0]);
    assert!(SMALL.decode_bytes(&[VOCAB]).is_err());
}

#[test]
fn reject_invalid_request_instead_of_falling_back_to_a_template() {
    for invalid in [
        json!({"messages":[],"enable_thinking":false,"reasoning_effort":"low"}),
        json!({"messages":[],"enable_thinking":true,"reasoning_effort":"off"}),
        json!({"messages":[],"reasoning_effort":"medium"}),
        json!({"messages":[],"preserve_thinking":"false"}),
        json!({"messages":[{"role":"unknown"}]}),
        json!({"messages":[{"role":"user","content":[{"type":"unknown"}]}]}),
        json!({"messages":[{"role":"assistant","tool_calls":[{"name":"a","arguments":"{"}]}]}),
        json!({"messages":[{"role":"assistant","tool_calls":[{"name":"a","arguments":[false]}]}]}),
    ] {
        if let Ok(request) = serde_json::from_value::<Chat>(invalid.clone()) {
            assert!(SMALL.render(&request).is_err(), "{invalid}");
        }
    }
}

#[test]
#[ignore = "set HF2Q_QWEN4_SOURCE to the original ADR-069 source directory"]
fn original_checkpoint_all_raw_bytes_and_wire() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("HF2Q_QWEN4_SOURCE").context("source directory")?,
    );
    let tok = Qwen4Tokenizer::load(&root)?;
    compare_wire(&tok);
    let mut digest = Sha256::new();
    for id in 0..VOCAB {
        let bytes = tok.decode_bytes(&[id])?;
        digest.update((bytes.len() as u32).to_le_bytes());
        digest.update(&bytes);
    }
    assert_eq!(hex::encode(digest.finalize()), WIRE["raw_sha256"]);
    let tmp = tempfile::tempdir()?;
    for name in [
        "tokenizer_config.json",
        "generation_config.json",
        "tiktoken.model",
    ] {
        std::fs::copy(root.join(name), tmp.path().join(name))?;
    }
    let vocab = tmp.path().join("tiktoken.model");
    let mut bytes = std::fs::read(&vocab)?;
    bytes[0] ^= 1;
    std::fs::write(vocab, bytes)?;
    assert!(Qwen4Tokenizer::load(tmp.path())
        .err()
        .unwrap()
        .to_string()
        .contains("identity mismatch"));
    Ok(())
}
