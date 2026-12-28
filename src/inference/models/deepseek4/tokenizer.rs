//! GGUF-driven DeepSeek-V4 GPT-2 BPE tokenizer.
//!
//! The pre-tokenizer is the exact three-Split DeepSeek-V3 sequence shipped by
//! the official 0731 checkpoint, followed by byte-level encoding. No Python or
//! external tokenizer process participates at runtime.

use ahash::AHashMap;
use anyhow::{anyhow, bail, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::Split;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::byte_level::ByteLevel as ByteLevelProcessor;
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

pub const NUMBER_REGEX: &str = "\\p{N}{1,3}";
pub const CJK_REGEX: &str = "[一-龥぀-ゟ゠-ヿ]+";
pub const MAIN_REGEX: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

/// `tokenizer.ggml.pre` names that select the three-regex sequence above.
/// `joyai-llm` (ds4's 0731 file) is an alias: the peer maps both names to
/// one case with the same three regexes and `clean_spaces = false`
/// (ADR-063 Q4-DS4-RACE L2).
pub const ACCEPTED_PRE_TYPES: [&str; 2] = ["deepseek-v3", "joyai-llm"];

mod token_type {
    pub const CONTROL: i32 = 3;
    pub const USER_DEFINED: i32 = 4;
}

/// Build the tokenizer solely from the converted artifact's embedded GGUF
/// metadata, mirroring the same source consumed by the peer.
pub fn build_tokenizer_from_gguf(gguf: &GgufFile) -> Result<Tokenizer> {
    let model = gguf
        .metadata_string("tokenizer.ggml.model")
        .ok_or_else(|| anyhow!("GGUF missing `tokenizer.ggml.model`"))?;
    if model != "gpt2" {
        bail!("DeepSeek-V4 tokenizer model must be gpt2, got {model:?}");
    }
    let pre = gguf
        .metadata_string("tokenizer.ggml.pre")
        .ok_or_else(|| anyhow!("GGUF missing `tokenizer.ggml.pre`"))?;
    if !ACCEPTED_PRE_TYPES.iter().any(|name| *name == pre) {
        bail!("DeepSeek-V4 tokenizer pre-type must be one of {ACCEPTED_PRE_TYPES:?}, got {pre:?}");
    }

    let tokens = read_string_array(gguf, "tokenizer.ggml.tokens")?;
    if tokens.is_empty() {
        bail!("`tokenizer.ggml.tokens` is empty");
    }
    let tokens: Vec<String> = tokens
        .into_iter()
        .enumerate()
        .map(|(index, token)| {
            if token.is_empty() {
                format!("[EMPTY_{index}]")
            } else {
                token
            }
        })
        .collect();
    let vocab: AHashMap<String, u32> = tokens
        .iter()
        .enumerate()
        .map(|(index, token)| (token.clone(), index as u32))
        .collect();
    if vocab.len() != tokens.len() {
        bail!(
            "duplicate DeepSeek-V4 GGUF tokens: {} unique vs {} entries",
            vocab.len(),
            tokens.len()
        );
    }
    let merges = read_string_array(gguf, "tokenizer.ggml.merges")?
        .into_iter()
        .enumerate()
        .map(|(index, merge)| {
            let mut halves = merge.splitn(2, ' ');
            let left = halves
                .next()
                .ok_or_else(|| anyhow!("merge[{index}] has no left half"))?;
            let right = halves
                .next()
                .ok_or_else(|| anyhow!("merge[{index}] = {merge:?} has no separator"))?;
            Ok((left.to_string(), right.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|error| anyhow!("build DeepSeek-V4 BPE: {error}"))?;

    let splits = [NUMBER_REGEX, CJK_REGEX, MAIN_REGEX]
        .into_iter()
        .map(|regex| {
            Split::new(
                tokenizers::pre_tokenizers::split::SplitPattern::Regex(regex.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map(PreTokenizerWrapper::Split)
            .map_err(|error| anyhow!("compile DeepSeek-V4 tokenizer regex: {error}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut pre_tokenizers = splits;
    pre_tokenizers.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
        false, true, false,
    )));

    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(Sequence::new(pre_tokenizers)));
    tokenizer.with_post_processor(Some(ByteLevelProcessor::new(true, false, true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(true, true, true)));
    register_atomic_tokens(gguf, &tokens, &mut tokenizer)?;
    if gguf.metadata_string("general.architecture") == Some(super::ARCH_DEEPSEEK41) {
        for (id, text) in [(128_799, "<｜System｜>"), (129_264, "<｜deepseek_image｜>")] {
            let encoded = tokenizer
                .encode(text, false)
                .map_err(|error| anyhow!("DeepSeek-V4.1 tokenizer atom {id}: {error}"))?;
            if tokens.get(id as usize).map(String::as_str) != Some(text)
                || encoded.get_ids() != [id]
            {
                bail!("DeepSeek-V4.1 tokenizer requires {text:?} as the single atom {id}");
            }
        }
    }
    Ok(tokenizer)
}

fn register_atomic_tokens(
    gguf: &GgufFile,
    tokens: &[String],
    tokenizer: &mut Tokenizer,
) -> Result<()> {
    let token_types = read_i32_array(gguf, "tokenizer.ggml.token_type").ok();
    if let Some(types) = token_types {
        if types.len() != tokens.len() {
            bail!(
                "tokenizer.ggml.token_type length {} != tokens length {}",
                types.len(),
                tokens.len()
            );
        }
        let control = types
            .iter()
            .zip(tokens)
            .filter(|(kind, _)| **kind == token_type::CONTROL)
            .map(|(_, token)| AddedToken::from(token.clone(), true))
            .collect::<Vec<_>>();
        let user_defined = types
            .iter()
            .zip(tokens)
            .filter(|(kind, _)| **kind == token_type::USER_DEFINED)
            .map(|(_, token)| AddedToken::from(token.clone(), false))
            .collect::<Vec<_>>();
        tokenizer.add_special_tokens(&control);
        tokenizer.add_tokens(&user_defined);
    } else {
        let control = [
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
        ]
        .into_iter()
        .filter_map(|key| gguf.metadata_u32(key))
        .filter_map(|id| tokens.get(id as usize))
        .map(|token| AddedToken::from(token.clone(), true))
        .collect::<Vec<_>>();
        tokenizer.add_special_tokens(&control);
    }
    Ok(())
}

fn read_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    let value = gguf
        .metadata(key)
        .ok_or_else(|| anyhow!("GGUF missing `{key}`"))?;
    let MetadataValue::Array(entries) = value else {
        bail!("`{key}` is not an array (got {value:?})");
    };
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| match entry {
            MetadataValue::String(value) => Ok(value.clone()),
            other => Err(anyhow!("`{key}`[{index}] is not a string ({other:?})")),
        })
        .collect()
}

fn read_i32_array(gguf: &GgufFile, key: &str) -> Result<Vec<i32>> {
    let value = gguf
        .metadata(key)
        .ok_or_else(|| anyhow!("GGUF missing `{key}`"))?;
    let MetadataValue::Array(entries) = value else {
        bail!("`{key}` is not an array (got {value:?})");
    };
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| match entry {
            MetadataValue::Int32(value) => Ok(*value),
            MetadataValue::Uint32(value) => Ok(*value as i32),
            MetadataValue::Int16(value) => Ok(*value as i32),
            MetadataValue::Uint16(value) => Ok(*value as i32),
            MetadataValue::Int8(value) => Ok(*value as i32),
            MetadataValue::Uint8(value) => Ok(*value as i32),
            other => Err(anyhow!("`{key}`[{index}] is not an integer ({other:?})")),
        })
        .collect()
}
