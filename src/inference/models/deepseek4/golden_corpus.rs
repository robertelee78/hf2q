//! Reproducible B1 inputs: real tokenizer output, never arithmetic token IDs.

use std::path::PathBuf;

use mlx_native::gguf::GgufFile;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::tokenizer::build_tokenizer_from_gguf;

const CONTRACT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/scripts/fixtures/deepseek4-agentic-prompt-contract-v2.json"
));
const CONTEXT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/scripts/fixtures/deepseek4-agentic-repo-context.txt"
));

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn token_digest(ids: &[u32]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"hf2q-u32le-v1\0");
    for token in ids {
        hash.update(token.to_le_bytes());
    }
    hex::encode(hash.finalize())
}

fn corpus_entry(id: &str, ids: &[u32], source: &str, policy: &str) -> Value {
    json!({
        "id": id,
        "token_ids": ids,
        "token_ids_sha256": token_digest(ids),
        "source_sha256": sha256(source.as_bytes()),
        "source_policy": policy,
    })
}

#[test]
#[ignore = "reads canonical GGUF tokenizer metadata and writes the complete B1 corpus; no model load"]
fn official_artifact_prepare_b1_corpus() {
    let model_path = PathBuf::from(std::env::var_os("HF2Q_DEEPSEEK4_GGUF").expect("model path"));
    let request_path =
        PathBuf::from(std::env::var_os("HF2Q_B1_AGENTIC_REQUEST").expect("agent1 request"));
    let output_path =
        PathBuf::from(std::env::var_os("HF2Q_B1_CORPUS_OUTPUT").expect("corpus output"));
    let contract: Value = serde_json::from_str(CONTRACT).expect("canonical fixture contract");
    let request_bytes = std::fs::read(&request_path).expect("read exact agent1 request");
    let agent = &contract["agents"][0];
    assert_eq!(agent["agent"], 1);
    assert_eq!(
        sha256(&request_bytes),
        agent["request_sha256"].as_str().unwrap()
    );
    assert_eq!(
        request_bytes.len() as u64,
        agent["request_bytes"].as_u64().unwrap()
    );
    assert_eq!(
        sha256(CONTEXT.as_bytes()),
        contract["repository_context"]["sha256"].as_str().unwrap()
    );
    let request: crate::serve::api::schema::ChatCompletionRequest =
        serde_json::from_slice(&request_bytes).expect("parse insertion-ordered request");
    let gguf = GgufFile::open(&model_path).expect("read canonical GGUF metadata");
    assert_eq!(
        std::fs::metadata(&model_path)
            .expect("model metadata")
            .len(),
        contract["model"]["bytes"].as_u64().unwrap()
    );
    let template = gguf
        .metadata_string("tokenizer.chat_template")
        .expect("embedded template");
    assert_eq!(
        sha256(template.as_bytes()),
        contract["chat_template"]["sha256"].as_str().unwrap()
    );
    let tokenizer = build_tokenizer_from_gguf(&gguf).expect("actual canonical tokenizer");
    let rendered = crate::serve::api::engine::render_chat_prompt_with_tools(
        template,
        &request.messages,
        request.tools.as_deref(),
        crate::serve::template_supports_enable_thinking(template),
        request.chat_template_kwargs.as_ref(),
    )
    .expect("production agentic rendering");
    assert_eq!(
        sha256(rendered.as_bytes()),
        agent["rendered_prompt_sha256"].as_str().unwrap()
    );
    let agentic = tokenizer
        .encode(rendered.as_str(), false)
        .expect("encode agentic fixture");
    assert_eq!(agentic.len(), 6684);
    assert_eq!(
        token_digest(agentic.get_ids()),
        agent["prompt_token_ids_sha256"].as_str().unwrap()
    );

    // Exact-length numerical prompts are explicitly token-boundary prefixes of
    // this fixed, meaningful repository text. They are not chat requests and
    // are not truncated substitutes for the complete agentic fixture above.
    let source = fixed_source();
    let encoded = tokenizer
        .encode(source.as_str(), false)
        .expect("encode fixed repository text");
    assert!(
        encoded.len() >= 9000,
        "fixed source must cover every declared prompt length"
    );
    let mut corpora = vec![corpus_entry(
        "agentic",
        agentic.get_ids(),
        &rendered,
        "complete insertion-ordered agent1 request from full-context-agentic-v2",
    )];
    for length in [128, 2048, 9000] {
        corpora.push(corpus_entry(
            &format!("prompt{length}"),
            &encoded.get_ids()[..length],
            &source,
            "token-boundary prefix of fixed two-pass repository-context source; encode(add_special_tokens=false)",
        ));
    }
    let output = json!({
        "schema": "hf2q-deepseek4-golden-corpus-v1",
        "model_sha256": contract["model"]["artifact_sha256"],
        "model_bytes": contract["model"]["bytes"],
        "context_capacity": 9216,
        "generation_steps": 8,
        "token_id_digest_encoding": "hf2q-u32le-v1",
        "agentic_contract_sha256": sha256(CONTRACT.as_bytes()),
        "agentic_request_sha256": sha256(&request_bytes),
        "source_text": source,
        "corpora": corpora,
    });
    validate_corpus(&tokenizer, &output).expect("bind generated corpus to its fixed authority");
    let mut bytes = serde_json::to_vec_pretty(&output).expect("serialize complete corpus vectors");
    bytes.push(b'\n');
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output_path)
        .expect("create new corpus output; never overwrite an existing golden input");
    file.write_all(&bytes).expect("write corpus");
    eprintln!(
        "B1 corpus {} sha256={}",
        output_path.display(),
        sha256(&bytes)
    );
}

fn fixed_source() -> String {
    format!(
        "Review this Rust CLI repository for correctness. Explain its conversion and serving boundaries.\n\n{CONTEXT}\n\nReview the same repository context again, checking cache and tool semantics.\n\n{CONTEXT}"
    )
}

/// Validate against independently re-derived inputs, not self-reported hashes.
/// Kept independent of the generated corpus file so the first preparation build
/// never requires a placeholder golden.
pub(super) fn validate_corpus(
    tokenizer: &tokenizers::Tokenizer,
    corpus: &Value,
) -> anyhow::Result<()> {
    use anyhow::{anyhow, ensure};

    let contract: Value = serde_json::from_str(CONTRACT)?;
    let agent = &contract["agents"][0];
    ensure!(
        corpus["schema"] == "hf2q-deepseek4-golden-corpus-v1",
        "corpus schema"
    );
    ensure!(
        corpus["model_sha256"] == contract["model"]["artifact_sha256"],
        "model digest"
    );
    ensure!(
        corpus["model_bytes"] == contract["model"]["bytes"],
        "model bytes"
    );
    ensure!(
        corpus["context_capacity"] == 9216,
        "frozen context capacity"
    );
    ensure!(corpus["generation_steps"] == 8, "frozen generation steps");
    ensure!(
        corpus["token_id_digest_encoding"] == "hf2q-u32le-v1",
        "token digest encoding"
    );
    ensure!(
        corpus["agentic_contract_sha256"] == sha256(CONTRACT.as_bytes()),
        "agentic contract"
    );
    ensure!(
        corpus["agentic_request_sha256"] == agent["request_sha256"],
        "agentic request"
    );
    let source = fixed_source();
    ensure!(
        corpus["source_text"].as_str() == Some(source.as_str()),
        "fixed corpus source"
    );
    let encoded = tokenizer
        .encode(source.as_str(), false)
        .map_err(|e| anyhow!("{e}"))?;
    ensure!(encoded.len() >= 9000, "fixed source is too short");
    let entries = corpus["corpora"]
        .as_array()
        .ok_or_else(|| anyhow!("corpora array"))?;
    ensure!(entries.len() == 4, "complete corpus inventory");
    for (entry, (id, length)) in entries.iter().zip([
        ("agentic", 6684),
        ("prompt128", 128),
        ("prompt2048", 2048),
        ("prompt9000", 9000),
    ]) {
        ensure!(entry["id"] == id, "corpus identity/order: {id}");
        let ids = entry["token_ids"]
            .as_array()
            .ok_or_else(|| anyhow!("token array: {id}"))?;
        ensure!(ids.len() == length, "token count: {id}");
        let mut hash = Sha256::new();
        hash.update(b"hf2q-u32le-v1\0");
        for (index, token) in ids.iter().enumerate() {
            let token = token
                .as_u64()
                .and_then(|t| u32::try_from(t).ok())
                .ok_or_else(|| anyhow!("invalid token: {id}/{index}"))?;
            hash.update(token.to_le_bytes());
            if id != "agentic" {
                ensure!(
                    token == encoded.get_ids()[index],
                    "changed fixed token: {id}/{index}"
                );
            }
        }
        let digest = hex::encode(hash.finalize());
        ensure!(entry["token_ids_sha256"] == digest, "token digest: {id}");
        if id == "agentic" {
            ensure!(
                entry["token_ids_sha256"] == agent["prompt_token_ids_sha256"],
                "full agentic vector"
            );
            ensure!(
                entry["source_sha256"] == agent["rendered_prompt_sha256"],
                "full agentic rendering"
            );
            ensure!(
                entry["source_policy"]
                    == "complete insertion-ordered agent1 request from full-context-agentic-v2",
                "agentic source policy"
            );
        } else {
            ensure!(
                entry["source_sha256"] == sha256(source.as_bytes()),
                "fixed source digest: {id}"
            );
            ensure!(entry["source_policy"] == "token-boundary prefix of fixed two-pass repository-context source; encode(add_special_tokens=false)", "fixed source policy: {id}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "validates B1 corpus through canonical tokenizer metadata without loading model weights"]
fn official_artifact_validate_b1_corpus() {
    let model_path = PathBuf::from(std::env::var_os("HF2Q_DEEPSEEK4_GGUF").expect("model path"));
    let corpus_path = PathBuf::from(std::env::var_os("HF2Q_B1_CORPUS").expect("corpus path"));
    let gguf = GgufFile::open(&model_path).expect("read canonical GGUF metadata");
    let tokenizer = build_tokenizer_from_gguf(&gguf).expect("actual canonical tokenizer");
    let bytes = std::fs::read(corpus_path).expect("read corpus");
    let corpus = serde_json::from_slice(&bytes).expect("parse corpus");
    validate_corpus(&tokenizer, &corpus).expect("canonical B1 corpus");
}
