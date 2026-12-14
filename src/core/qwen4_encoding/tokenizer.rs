use crate::core::bounded_file::read_bounded_regular_nofollow;
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;
use tiktoken_rs::CoreBPE;

pub const BASE: u32 = 248044;
pub const VOCAB: u32 = 248320;
pub const EOS: [u32; 2] = [248046, 248044];
pub(super) const IM_START: u32 = 248045;
pub(super) const IM_END: u32 = EOS[0];
pub(super) const VISION_START: u32 = 248053;
pub(super) const VISION_END: u32 = 248054;
pub(super) const IMAGE: u32 = 248056;
pub(super) const VIDEO: u32 = 248057;
pub(crate) const CALL: u32 = 248058;
pub(crate) const END_CALL: u32 = 248059;
pub(super) const THINK: u32 = 248068;
pub(crate) const END_THINK: u32 = 248069;

pub(crate) const TOKENIZER_FILES: [(&str, &str); 3] = [
    ("tiktoken.model", "tokenizer.qwen4.tiktoken_model"),
    ("tokenizer_config.json", "tokenizer.qwen4.tokenizer_config"),
    ("generation_config.json", "tokenizer.qwen4.generation_config"),
];

pub(crate) fn verified_gguf_tokenizer(file: &mlx_native::gguf::GgufFile) -> Result<[&str; 3]> {
    use mlx_native::gguf::MetadataValue as V;
    ensure!(
        file.metadata_string("general.architecture") == Some("qwen4exp")
            && file.metadata_string("tokenizer.ggml.model") == Some("qwen4")
            && file.metadata_u32("tokenizer.ggml.bos_token_id") == Some(BASE)
            && file.metadata_u32("tokenizer.ggml.eos_token_id") == Some(EOS[0])
            && matches!(file.metadata("tokenizer.qwen4.eos_token_ids"), Some(V::Array(ids))
                if ids.len() == EOS.len() && ids.iter().zip(EOS).all(|(x, y)| matches!(x, V::Int32(n) if *n == y as i32))),
        "Qwen4 GGUF tokenizer protocol or stop IDs mismatch"
    );
    let lock: Value = serde_json::from_str(include_str!("../../../docs/research/adr069-hub-lock.json"))?;
    let mut result = [""; 3];
    for (out, (name, key)) in result.iter_mut().zip(TOKENIZER_FILES) {
        *out = file.metadata_string(key).with_context(|| format!("missing {key}"))?;
        let member = &lock["target"]["files"][name];
        ensure!(out.len() as u64 == member["size"]
            && hex::encode(Sha256::digest(out.as_bytes())) == member["sha256"],
            "Qwen4 identity mismatch: {name}");
    }
    Ok(result)
}

/// Only the original pinned ranks and token spellings define the protocol.
/// Never resolve a template, load Python or use the GPT-2 display alphabet.
pub struct Qwen4Tokenizer(pub(super) CoreBPE);

impl Qwen4Tokenizer {
    pub fn load(directory: &Path) -> Result<Self> {
        let lock: Value =
            serde_json::from_str(include_str!("../../../docs/research/adr069-hub-lock.json"))?;
        let read = |name: &str| -> Result<Vec<u8>> {
            let entry = &lock["target"]["files"][name];
            let size = entry["size"].as_u64().context("missing Qwen4 lock entry")?;
            let bytes = read_bounded_regular_nofollow(&directory.join(name), size)?
                .with_context(|| format!("invalid Qwen4 member {name}"))?;
            ensure!(
                bytes.len() as u64 == size
                    && hex::encode(Sha256::digest(&bytes)) == entry["sha256"],
                "Qwen4 identity mismatch: {name}"
            );
            Ok(bytes)
        };
        Self::from_parts(
            std::str::from_utf8(&read("tiktoken.model")?)?,
            &read("tokenizer_config.json")?,
            &read("generation_config.json")?,
        )
    }

    pub fn from_gguf(file: &mlx_native::gguf::GgufFile) -> Result<Self> {
        let [model, config, generation] = verified_gguf_tokenizer(file)?;
        Self::from_parts(model, config.as_bytes(), generation.as_bytes())
    }

    fn from_parts(model: &str, config: &[u8], generation: &[u8]) -> Result<Self> {
        let config: Value = serde_json::from_slice(config)?;
        let generation: Value = serde_json::from_slice(generation)?;
        ensure!(
            generation["eos_token_id"] == serde_json::json!(EOS),
            "Qwen4 EOS mismatch"
        );
        let ranks = model
            .lines()
            .enumerate()
            .map(|(i, line)| {
                let (raw, rank) = line.split_once(' ').context("missing BPE rank")?;
                let rank: u32 = rank.parse()?;
                ensure!(
                    rank == i as u32 && rank < BASE,
                    "noncontiguous Qwen4 BPE ranks"
                );
                Ok((STANDARD.decode(raw)?, rank))
            })
            .collect::<Result<_>>()?;
        let specials = (BASE..VOCAB)
            .map(|id| {
                let spelling = config["added_tokens_decoder"][id.to_string()]["content"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
                (spelling, id)
            })
            .collect();
        let regex = config["pretokenize_regex"]
            .as_str()
            .context("missing Qwen4 regex")?;
        Ok(Self(CoreBPE::new(ranks, specials, regex)?))
    }

    /// One complete ordinary segment. Protocol IDs can only be appended by the renderer.
    pub fn ordinary(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.0.encode(text, &Default::default())?.0)
    }

    /// Preserves arbitrary fragments, including NUL and incomplete UTF-8.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        Ok(self.0.decode_bytes(ids)?)
    }
}
