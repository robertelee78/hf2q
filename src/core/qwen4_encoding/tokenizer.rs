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
        let config: Value = serde_json::from_slice(&read("tokenizer_config.json")?)?;
        let generation: Value = serde_json::from_slice(&read("generation_config.json")?)?;
        ensure!(
            generation["eos_token_id"] == serde_json::json!(EOS),
            "Qwen4 EOS mismatch"
        );
        let bytes = read("tiktoken.model")?;
        let ranks = std::str::from_utf8(&bytes)?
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
