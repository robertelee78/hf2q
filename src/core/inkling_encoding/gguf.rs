//! Standard byte-level BPE metadata, with the family's native control protocol.
use super::{Encoding, InklingTokenizer, EOS, ORDINARY, TOKENS};
use anyhow::{ensure, Context, Result};
use mlx_native::gguf::{GgufFile, MetadataValue as M};
use sha2::{Digest, Sha256};
use tokenizers::{
    models::bpe::BPE,
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
    SplitDelimiterBehavior, Tokenizer,
};

// H's Split(Isolated), followed by ByteLevel without its own regex or prefix space.
const SPLITTER: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(super) fn hash_field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn array<'a>(file: &'a GgufFile, key: &str) -> Result<&'a [M]> {
    match file.metadata(key) {
        Some(M::Array(values)) => Ok(values),
        _ => anyhow::bail!("missing or invalid {key}"),
    }
}

fn text(value: &M) -> Result<&str> {
    match value {
        M::String(text) => Ok(text),
        _ => anyhow::bail!("non-string Inkling vocabulary or merge"),
    }
}

// Inverse of GPT-2's reversible display alphabet. Reserved tokens do not use it.
fn byte(character: char) -> Option<u8> {
    let code = character as u32;
    if (33..=126).contains(&code) || (161..=172).contains(&code) || (174..=255).contains(&code) {
        return Some(code as u8);
    }
    match code {
        256..=288 => Some((code - 256) as u8),
        289..=322 => Some((code - 162) as u8),
        323 => Some(173),
        _ => None,
    }
}

fn control(id: u32) -> Option<&'static str> {
    Some(match id {
        199999 => "<|endoftext|>",
        200000 => "<|message_user|>",
        200001 => "<|message_model|>",
        200002 => "<|message_system|>",
        200003 => "<|message_tool|>",
        200004 => "<|content_text|>",
        200005 => "<|content_image|>",
        200006 => "<|content_model_end_sampling|>",
        200008 => "<|content_thinking|>",
        200010 => "<|end_message|>",
        200022 => "<|content_tool_error|>",
        200024 => "<|content_xml|>",
        200028 => "<|begin_of_text|>",
        200049 => "<|content_invoke_tool_json|>",
        200057 => "<|content_invoke_tool_text|>",
        _ => return None,
    })
}

fn merge(value: &serde_json::Value) -> Result<(&str, &str)> {
    if let Some(pair) = value.as_str() {
        return pair.split_once(' ').context("invalid tokenizer merge");
    }
    let pair = value.as_array().context("invalid tokenizer merge")?;
    ensure!(pair.len() == 2, "invalid tokenizer merge");
    Ok((
        pair[0].as_str().context("invalid merge left piece")?,
        pair[1].as_str().context("invalid merge right piece")?,
    ))
}

impl InklingTokenizer {
    /// An explicit override must describe the same effective vocabulary and
    /// protocol as the already selected weights. No publisher or digest pin.
    pub fn validate_override(&self, path: &std::path::Path) -> Result<()> {
        let Encoding::Public {
            tokenizer,
            spellings,
        } = &self.encoding
        else {
            anyhow::bail!("tokenizer overrides require the ordinary GGUF route")
        };
        let bytes = crate::core::bounded_file::read_bounded_regular_nofollow(path, 32 << 20)?
            .with_context(|| format!("invalid tokenizer override {}", path.display()))?;
        let actual: serde_json::Value = serde_json::from_slice(&bytes)?;
        let expected: serde_json::Value = serde_json::from_str(
            &tokenizer
                .to_string(false)
                .map_err(|error| anyhow::anyhow!("{error}"))?,
        )?;
        ensure!(
            actual["normalizer"].is_null()
                && (actual["post_processor"].is_null()
                    || actual["post_processor"]["type"] == "ByteLevel")
                && actual["padding"].is_null()
                && actual["truncation"].is_null(),
            "tokenizer override changes preprocessing or token insertion"
        );
        let model = &actual["model"];
        ensure!(
            model["type"] == "BPE"
                && model["ignore_merges"] == true
                && model["unk_token"].is_null()
                && model["continuing_subword_prefix"].is_null()
                && model["end_of_word_suffix"].is_null()
                && model["byte_fallback"].as_bool() != Some(true)
                && (model["dropout"].is_null() || model["dropout"].as_f64() == Some(0.)),
            "tokenizer override changes Inkling BPE semantics"
        );
        let vocab = model["vocab"]
            .as_object()
            .context("missing override vocabulary")?;
        let ordinary = expected["model"]["vocab"]
            .as_object()
            .context("missing vocabulary")?;
        ensure!(
            vocab
                .values()
                .filter(|id| id.as_u64().is_some_and(|id| id < u64::from(ORDINARY)))
                .count()
                == ORDINARY as usize
                && ordinary
                    .iter()
                    .all(|(piece, id)| vocab.get(piece) == Some(id)),
            "tokenizer override changes ordinary token IDs"
        );
        let merges = model["merges"]
            .as_array()
            .context("missing override merges")?;
        let expected_merges = expected["model"]["merges"]
            .as_array()
            .context("missing merges")?;
        ensure!(
            merges.len() == expected_merges.len(),
            "tokenizer override changes merge order"
        );
        for (actual, expected) in merges.iter().zip(expected_merges) {
            ensure!(
                merge(actual)? == merge(expected)?,
                "tokenizer override changes merge order"
            );
        }
        let pre = &actual["pre_tokenizer"];
        let parts = pre["pretokenizers"]
            .as_array()
            .context("missing native pre-tokenizer")?;
        ensure!(
            pre["type"] == "Sequence"
                && parts.len() == 2
                && parts[0]["type"] == "Split"
                && parts[0]["pattern"]["Regex"] == SPLITTER
                && parts[0]["behavior"] == "Isolated"
                && parts[0]["invert"] == false
                && parts[1]["type"] == "ByteLevel"
                && parts[1]["add_prefix_space"] == false
                && parts[1]["use_regex"] == false,
            "tokenizer override changes Inkling splitting"
        );
        let added = actual
            .get("added_tokens")
            .and_then(|value| value.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for id in ORDINARY..TOKENS {
            let spelling = std::str::from_utf8(&spellings[id as usize])?;
            ensure!(
                added
                    .iter()
                    .any(|token| token["id"].as_u64() == Some(u64::from(id))
                        && token["content"] == spelling)
                    || vocab.get(spelling).and_then(|value| value.as_u64()) == Some(u64::from(id)),
                "tokenizer override changes native control {id}"
            );
        }
        Ok(())
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        ensure!(
            file.metadata_string("tokenizer.ggml.model") == Some("gpt2")
                && file.metadata_string("tokenizer.ggml.pre") == Some("inkling2"),
            "unsupported Inkling tokenizer model or splitter"
        );
        for (key, expected) in [
            ("tokenizer.ggml.eos_token_id", EOS),
            ("tokenizer.ggml.padding_token_id", 199999),
        ] {
            ensure!(file.metadata_u32(key) == Some(expected), "invalid {key}");
        }
        for key in [
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_space_prefix",
        ] {
            ensure!(
                matches!(file.metadata(key), None | Some(M::Bool(false))),
                "unsupported {key}"
            );
        }
        let tokens = array(file, "tokenizer.ggml.tokens")?;
        let types = file
            .metadata("tokenizer.ggml.token_type")
            .map(|_| array(file, "tokenizer.ggml.token_type"))
            .transpose()?;
        ensure!(
            tokens.len() == TOKENS as usize
                && types.is_none_or(|types| types.len() == tokens.len()),
            "wrong Inkling vocabulary size"
        );
        let mut vocab = ahash::AHashMap::with_capacity(ORDINARY as usize);
        let mut spellings = Vec::with_capacity(tokens.len());
        let mut covered = [false; 256];
        let mut identity = Sha256::new_with_prefix(b"inkling2-ordered-bpe-ignore-merges-v1");
        hash_field(&mut identity, SPLITTER.as_bytes());
        let mut reserved = std::collections::HashSet::new();
        for (id, token) in tokens.iter().enumerate() {
            let spelling = text(token)?;
            let kind = types.map(|types| &types[id]);
            let bytes = if id < ORDINARY as usize {
                ensure!(
                    kind.is_none_or(|kind| kind.as_u32() == Some(1)),
                    "invalid ordinary token type {id}"
                );
                ensure!(
                    !spelling.is_empty() && vocab.insert(spelling.to_owned(), id as u32).is_none(),
                    "empty or duplicate ordinary token {id}"
                );
                spelling
                    .chars()
                    .map(|c| byte(c).context("invalid byte-level token alphabet"))
                    .collect::<Result<Vec<_>>>()?
            } else {
                ensure!(
                    kind.is_none_or(|kind| matches!(kind.as_u32(), Some(3 | 4)))
                        && !spelling.is_empty()
                        && reserved.insert(spelling)
                        && control(id as u32).is_none_or(|expected| spelling == expected),
                    "invalid native control {id}"
                );
                spelling.as_bytes().to_vec()
            };
            if id < ORDINARY as usize && bytes.len() == 1 {
                covered[bytes[0] as usize] = true;
            }
            hash_field(&mut identity, &bytes);
            spellings.push(bytes);
        }
        // Without every byte token the model could silently drop unknown input.
        ensure!(
            covered.into_iter().all(|present| present),
            "missing Inkling byte token"
        );
        let merges = array(file, "tokenizer.ggml.merges")?
            .iter()
            .map(|value| {
                let (a, b) = text(value)?
                    .split_once(' ')
                    .context("invalid Inkling merge pair")?;
                ensure!(
                    !a.is_empty() && !b.is_empty() && !b.contains(' '),
                    "invalid Inkling merge pair"
                );
                hash_field(&mut identity, a.as_bytes());
                hash_field(&mut identity, b.as_bytes());
                Ok((a.to_owned(), b.to_owned()))
            })
            .collect::<Result<Vec<_>>>()?;
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(true)
            .build()
            .map_err(|error| anyhow::anyhow!("Inkling BPE: {error}"))?;
        let split = Split::new(
            SplitPattern::Regex(SPLITTER.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|error| anyhow::anyhow!("Inkling splitter: {error}"))?;
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, true, false).into(),
        ])));
        Ok(Self {
            encoding: Encoding::Public {
                tokenizer,
                spellings,
            },
            identity: hex::encode(identity.finalize()),
            written: Default::default(),
        })
    }
}
