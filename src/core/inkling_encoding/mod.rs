//! Inkling 2 Mini's native token protocol. Templates are export data, never executable input.
//! Only the renderer inserts controls. The tokenizer's other 966 model rows have no text meaning.
mod gguf;
mod json;
mod parser;
mod render;
#[cfg(test)]
mod tests;

pub(crate) use json::Fields;
pub use parser::{Channel, Event, Output, Parser};
pub(crate) use render::parse_effort;
pub use render::{Chat, ImageSize, Message, Prompt};

use crate::core::bounded_file::read_bounded_regular_nofollow;
use crate::core::written::{Spelling, Written};
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{path::Path, sync::LazyLock};
use tiktoken_rs::CoreBPE;

pub const ORDINARY: u32 = 199998;
pub const TOKENS: u32 = 200058;
pub const EOS: u32 = 200006;
const USER: u32 = 200000;
pub(crate) const ASSISTANT: u32 = 200001;
const SYSTEM: u32 = 200002;
const TOOL: u32 = 200003;
pub(crate) const TEXT: u32 = 200004;
pub(crate) const IMAGE: u32 = 200005;
pub(crate) const THINK: u32 = 200008;
pub(crate) const END: u32 = 200010;
const XML: u32 = 200024;
pub(crate) const CALL: u32 = 200049;
pub(crate) const PATCH: u32 = 200054;
const TOOL_TEXT: u32 = 200057;

/// Where the last user message starts, with all its parts.
pub(crate) fn last_message(ids: &[u32]) -> Option<usize> {
    let (mut start, mut role) = (None, 0);
    for (i, &id) in ids.iter().enumerate() {
        if matches!(id, USER | ASSISTANT | SYSTEM | TOOL) {
            if id == USER && role != USER {
                start = Some(i);
            }
            role = id;
        }
    }
    start
}

pub(crate) fn asset_lock(name: &str) -> &'static Value {
    static LOCK: LazyLock<Value> = LazyLock::new(|| {
        serde_json::from_str(include_str!("../../../docs/research/adr070-hub-lock.json"))
            .expect("ADR-070 H lock")
    });
    &LOCK["target"]["files"][name]
}

pub(crate) fn asset(root: &Path, name: &str) -> Result<Vec<u8>> {
    let lock = asset_lock(name);
    let size = lock["size"]
        .as_u64()
        .context("missing tokenizer asset lock")?;
    let bytes = read_bounded_regular_nofollow(&root.join(name), size)?
        .with_context(|| format!("invalid Inkling tokenizer asset {name}"))?;
    ensure!(
        bytes.len() as u64 == size && hex::encode(Sha256::digest(&bytes)) == lock["sha256"],
        "Inkling tokenizer identity mismatch: {name}"
    );
    Ok(bytes)
}

enum Encoding {
    Source(CoreBPE),
    Public {
        tokenizer: tokenizers::Tokenizer,
        spellings: Vec<Vec<u8>>,
    },
}

/// A long text in parts that give the same tokens as the whole. No match of the
/// splitter holds a line break and a letter or digit after it, none looks back,
/// and a run of spaces that ends in a line break never needs its lookahead.
fn parts(text: &str) -> Vec<&str> {
    const PART: usize = 4096;
    let bytes = text.as_bytes();
    let (mut parts, mut from) = (Vec::new(), 0);
    while bytes.len() - from > 2 * PART {
        let mut pairs = bytes[from + PART..].windows(2);
        let Some(i) = pairs.position(|w| w[0] == b'\n' && w[1].is_ascii_alphanumeric()) else {
            break;
        };
        let to = from + PART + i + 1;
        parts.push(&text[from..to]);
        from = to;
    }
    parts.push(&text[from..]);
    parts
}

pub struct InklingTokenizer {
    encoding: Encoding,
    identity: String,
    /// The tokens of the answers so far.
    written: Written,
}

impl Spelling for InklingTokenizer {
    const CONTROLS: u32 = ORDINARY;
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        self.decode_bytes(ids)
    }
}

impl InklingTokenizer {
    pub fn load(root: &Path) -> Result<Self> {
        // The authenticated HF file pins all 424413 merges and the Unicode splitter.
        // Runtime BPE uses H's equivalent byte ranks, not the display alphabet.
        #[derive(Deserialize)]
        struct Spec {
            pre_tokenizer: Value,
        }
        let spec: Spec = serde_json::from_slice(&asset(root, "tokenizer.json")?)?;
        let regex = spec.pre_tokenizer["pretokenizers"][0]["pattern"]["Regex"]
            .as_str()
            .context("missing Inkling splitter")?;
        let config: Value = serde_json::from_slice(&asset(root, "tokenizer_config.json")?)?;
        let flat = asset(root, "tiktoken/tokenizer.model")?;
        let mut lines = std::str::from_utf8(&flat)?.lines();
        let mut identity = Sha256::new_with_prefix(b"inkling2-corebpe-v1");
        gguf::hash_field(&mut identity, regex.as_bytes());
        let mut next = |id: u32| -> Result<Vec<u8>> {
            let (data, rank) = lines
                .next()
                .and_then(|line| line.split_once(' '))
                .context("missing Inkling rank")?;
            ensure!(rank.parse::<u32>()? == id, "noncontiguous Inkling rank");
            let bytes = STANDARD.decode(data)?;
            gguf::hash_field(&mut identity, &bytes);
            Ok(bytes)
        };
        let ranks = (0..ORDINARY)
            .map(|id| Ok((next(id)?, id)))
            .collect::<Result<_>>()?;
        let reserved = (ORDINARY..TOKENS)
            .map(|id| {
                let text = String::from_utf8(next(id)?)?;
                ensure!(
                    config["added_tokens_decoder"][id.to_string()]["content"] == text,
                    "Inkling control identity {id}"
                );
                Ok((text, id))
            })
            .collect::<Result<_>>()?;
        ensure!(lines.next().is_none(), "extra Inkling ranks");
        Ok(Self {
            encoding: Encoding::Source(CoreBPE::new(ranks, reserved, regex)?),
            identity: hex::encode(identity.finalize()),
            written: Default::default(),
        })
    }

    /// Identity of this instance's actual encoding and decoding semantics.
    pub fn semantic_identity(&self) -> &str {
        &self.identity
    }

    pub fn ordinary(&self, text: &str) -> Result<Vec<u32>> {
        match &self.encoding {
            Encoding::Source(bpe) => Ok(bpe.encode(text, &Default::default())?.0),
            Encoding::Public { tokenizer, .. } => {
                let ids = parts(text).into_par_iter().map(|part| {
                    tokenizer
                        .encode(part, false)
                        .map(|encoding| encoding.get_ids().to_vec())
                        .map_err(|error| anyhow::anyhow!("Inkling BPE: {error}"))
                });
                Ok(ids.collect::<Result<Vec<_>>>()?.concat())
            }
        }
    }
    /// Remember the answers in `ids` that start at `from` or later.
    pub(crate) fn learn(&self, ids: &[u32], from: usize) {
        let mut role = 0;
        let opens = |id| {
            if matches!(id, USER | ASSISTANT | SYSTEM | TOOL) {
                role = id;
            }
            role == ASSISTANT && matches!(id, THINK | TEXT | CALL)
        };
        self.written.learn(self, opens, ids, ids, from);
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        ensure!(
            ids.iter().all(|&id| id < TOKENS),
            "no Inkling spelling for padded logit"
        );
        match &self.encoding {
            Encoding::Source(bpe) => Ok(bpe.decode_bytes(ids)?),
            Encoding::Public { spellings, .. } => {
                let len = ids.iter().map(|&id| spellings[id as usize].len()).sum();
                let mut bytes = Vec::with_capacity(len);
                for &id in ids {
                    bytes.extend_from_slice(&spellings[id as usize]);
                }
                Ok(bytes)
            }
        }
    }
}
