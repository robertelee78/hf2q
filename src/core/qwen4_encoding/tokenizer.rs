use crate::core::bounded_file::read_bounded_regular_nofollow;
use crate::core::tokenizer_adapter::byte_level_byte;
use crate::core::written::Spelling;
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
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

/// Never resolve a template, load Python or use the GPT-2 display alphabet.
pub struct Qwen4Tokenizer(pub(super) CoreBPE);

impl Qwen4Tokenizer {
    pub fn load(directory: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<Vec<u8>> {
            read_bounded_regular_nofollow(&directory.join(name), 64 << 20)?
                .with_context(|| format!("missing {name}"))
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

/// Token spellings and types as GGUF files hold them.
pub(crate) type Vocabulary = (Vec<String>, Vec<i32>);

const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const UNUSED: i32 = 5;

/// `named` spells the tokens after the ordinary ones.
fn vocabulary(mut tokens: Vec<String>, named: impl Fn(u32) -> Option<String>) -> Result<Vocabulary> {
    ensure!(tokens.len() == BASE as usize, "Qwen4 has {BASE} ordinary tokens, but this tokenizer has {}", tokens.len());
    let mut types = vec![NORMAL; tokens.len()];
    for id in BASE..VOCAB {
        let name = named(id);
        types.push(if name.is_some() { CONTROL } else { UNUSED });
        tokens.push(name.unwrap_or_else(|| format!("[PAD{id}]")));
    }
    for (id, text) in PROTOCOL {
        ensure!(tokens[id as usize] == text, "token {id} must be {text} in a Qwen4 tokenizer, but this one has {}", tokens[id as usize]);
    }
    Ok((tokens, types))
}

/// The vocabulary of tiktoken.model and tokenizer_config.json.
pub(crate) fn gguf_vocabulary(model: &str, config: &[u8]) -> Result<Vocabulary> {
    let config: Value = serde_json::from_slice(config)?;
    let regex = config["pretokenize_regex"].as_str();
    ensure!(regex.is_none_or(|regex| regex == SPLIT), "hf2q does not implement this tokenizer's pretokenize_regex");
    let mut display = ['\0'; 256];
    for c in '\u{21}'..='\u{143}' {
        if let Some(byte) = byte_level_byte(c) {
            display[usize::from(byte)] = c;
        }
    }
    let mut tokens = Vec::with_capacity(VOCAB as usize);
    for line in model.lines() {
        let (raw, rank) = line.split_once(' ').context("missing BPE rank")?;
        ensure!(rank.parse() == Ok(tokens.len()), "noncontiguous Qwen4 BPE ranks");
        tokens.push(STANDARD.decode(raw)?.iter().map(|&b| display[usize::from(b)]).collect());
    }
    vocabulary(tokens, |id| config["added_tokens_decoder"][id.to_string()]["content"].as_str().map(str::to_owned))
}

/// The vocabulary and merges of a tokenizer.json.
pub(crate) fn json_vocabulary(raw: &[u8]) -> Result<(Vocabulary, Vec<String>)> {
    let root: Value = serde_json::from_slice(raw)?;
    // hf2q splits text with the Qwen4 rule and merges in the order of the token numbers.
    let mut steps = vec![&root["pre_tokenizer"]];
    while let Some(step) = steps.pop() {
        steps.extend(step["pretokenizers"].as_array().into_iter().flatten());
        ensure!(match step["type"].as_str() {
            Some("Split") => step["pattern"]["Regex"] == SPLIT,
            kind => matches!(kind, None | Some("Sequence" | "ByteLevel")),
        },
            "hf2q does not implement this tokenizer's rule for splitting text");
    }
    let mut names = std::collections::BTreeMap::new();
    for (text, id) in root["model"]["vocab"].as_object().context("no BPE vocabulary")? {
        names.insert(id.as_u64().context("a token has no number")?, text.clone());
    }
    for token in root["added_tokens"].as_array().into_iter().flatten() {
        let text = token["content"].as_str().context("an added token has no text")?;
        names.insert(token["id"].as_u64().context("an added token has no number")?, text.into());
    }
    ensure!(names.keys().all(|&id| id < u64::from(VOCAB)), "Qwen4 has {VOCAB} tokens, but this tokenizer has more");
    let tokens = (0..u64::from(BASE)).map_while(|id| names.get(&id).cloned()).collect();
    let merges: Vec<String> = root["model"]["merges"].as_array().context("no BPE merges")?.iter()
        .map(|merge| match merge {
            Value::String(text) => Some(text.clone()),
            pair => Some(format!("{} {}", pair[0].as_str()?, pair[1].as_str()?)),
        })
        .collect::<Option<_>>().context("invalid BPE merge")?;
    let vocab = &root["model"]["vocab"];
    let mut last = 0;
    for merge in &merges {
        let id = vocab[merge.replacen(' ', "", 1)].as_u64().with_context(|| format!("BPE merge {merge:?} makes no token"))?;
        ensure!(id > last, "the BPE merges of this tokenizer are not in the order of its tokens, which hf2q does not implement");
        last = id;
    }
    Ok((vocabulary(tokens, |id| names.get(&u64::from(id)).cloned())?, merges))
}
