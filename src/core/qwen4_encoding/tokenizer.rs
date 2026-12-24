use crate::core::bounded_file::read_bounded_regular_nofollow;
use crate::core::tokenizer_adapter::byte_level_byte;
use crate::core::written::Spelling;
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
pub(crate) const THINK: u32 = 248068;
pub(crate) const END_THINK: u32 = 248069;

/// The pre-tokenizer of the published checkpoint. GGUF files name it `qwen4`
/// but do not carry it.
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Tokens the chat protocol and the graph refer to by number.
const PROTOCOL: [(u32, &str); 12] = [
    (BASE, "<|endoftext|>"),
    (IM_START, "<|im_start|>"),
    (IM_END, "<|im_end|>"),
    (VISION_START, "<|vision_start|>"),
    (VISION_END, "<|vision_end|>"),
    (IMAGE, "<|image_pad|>"),
    (VIDEO, "<|video_pad|>"),
    (CALL, "<tool_call>"),
    (END_CALL, "</tool_call>"),
    (THINK, "<think>"),
    (END_THINK, "</think>"),
    (248067, "</tool_response>"),
];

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

    /// GGUF files keep the ordinary tokens in rank order, spelled in the
    /// GPT-2 display alphabet, and the protocol tokens after them.
    pub fn from_gguf(file: &mlx_native::gguf::GgufFile) -> Result<Self> {
        use mlx_native::gguf::MetadataValue as V;
        let Some(V::Array(tokens)) = file.metadata("tokenizer.ggml.tokens") else {
            anyhow::bail!("the file has no tokenizer (tokenizer.ggml.tokens)")
        };
        ensure!(
            tokens.len() == VOCAB as usize,
            "Qwen4 has {VOCAB} tokens, but this file lists {}",
            tokens.len()
        );
        let token = |id: u32| {
            tokens[id as usize]
                .as_str()
                .with_context(|| format!("token {id} is not a string"))
        };
        for (id, text) in PROTOCOL {
            ensure!(
                token(id)? == text,
                "token {id} must be {text} in a Qwen4 tokenizer, but this file has {}",
                token(id)?
            );
        }
        let ranks = (0..BASE)
            .map(|id| {
                let bytes = token(id)?
                    .chars()
                    .map(byte_level_byte)
                    .collect::<Option<Vec<_>>>()
                    .with_context(|| format!("token {id} is not a byte-level token"))?;
                Ok((bytes, id))
            })
            .collect::<Result<_>>()?;
        let specials = (BASE..VOCAB)
            .map(|id| Ok((token(id)?.to_owned(), id)))
            .collect::<Result<_>>()?;
        Ok(Self(CoreBPE::new(ranks, specials, SPLIT)?))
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

impl Spelling for Qwen4Tokenizer {
    const CONTROLS: u32 = BASE;
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        self.decode_bytes(ids)
    }
}

/// The vocabulary as GGUF files hold it: token spellings and types.
pub(crate) fn gguf_vocabulary(model: &str, config: &[u8]) -> Result<(Vec<String>, Vec<i32>)> {
    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    const UNUSED: i32 = 5;
    let config: Value = serde_json::from_slice(config)?;
    let mut display = ['\0'; 256];
    for c in '\u{21}'..='\u{143}' {
        if let Some(byte) = byte_level_byte(c) {
            display[usize::from(byte)] = c;
        }
    }
    let mut tokens = Vec::with_capacity(VOCAB as usize);
    let mut types = Vec::with_capacity(VOCAB as usize);
    for line in model.lines() {
        let (raw, rank) = line.split_once(' ').context("missing BPE rank")?;
        ensure!(rank.parse() == Ok(tokens.len()), "noncontiguous Qwen4 BPE ranks");
        tokens.push(STANDARD.decode(raw)?.iter().map(|&b| display[usize::from(b)]).collect());
        types.push(NORMAL);
    }
    ensure!(tokens.len() == BASE as usize, "wrong Qwen4 vocabulary");
    for id in BASE..VOCAB {
        let named = config["added_tokens_decoder"][id.to_string()]["content"].as_str();
        tokens.push(named.map_or_else(|| format!("[PAD{id}]"), str::to_owned));
        types.push(if named.is_some() { CONTROL } else { UNUSED });
    }
    Ok((tokens, types))
}
