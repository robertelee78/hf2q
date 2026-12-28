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
    pub const NORMAL: i32 = 1;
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
    if let Some(mut types) = token_types {
        if types.len() != tokens.len() {
            bail!(
                "tokenizer.ggml.token_type length {} != tokens length {}",
                types.len(),
                tokens.len()
            );
        }
        if gguf.metadata_string("general.architecture") == Some(super::ARCH_DEEPSEEK41) {
            correct_marker_types(&mut types, tokens);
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

/// Some converters type the model's markers, such as `<｜User｜>`, as ordinary
/// text. They would then be split into pieces that the model never saw in this
/// place, so in a V4.1 vocabulary they keep the types of the original.
fn correct_marker_types(types: &mut [i32], tokens: &[String]) {
    const TEXT: [&str; 5] = ["<think>", "</think>", "｜DSML｜", "<dsml:", "</dsml:"];
    let mut corrected = 0;
    for id in (128_799..=128_845).chain([129_264]) {
        let (Some(token), Some(kind)) = (tokens.get(id), types.get_mut(id)) else {
            return;
        };
        let original = if TEXT.contains(&token.as_str()) {
            token_type::USER_DEFINED
        } else if token == "<|EOT|>" || (token.starts_with("<｜") && token.ends_with("｜>")) {
            token_type::CONTROL
        } else {
            continue;
        };
        if *kind == token_type::NORMAL {
            *kind = original;
            corrected += 1;
        }
    }
    if corrected > 0 {
        // One start reads the tokenizer more than once.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "this file types {corrected} of the model's special tokens as ordinary text; \
                 hf2q reads them as special, as in the original model"
            );
        });
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_regex_sequence_is_pinned() {
        assert_eq!(NUMBER_REGEX, "\\p{N}{1,3}");
        assert_eq!(CJK_REGEX, "[一-龥぀-ゟ゠-ヿ]+");
        assert!(MAIN_REGEX.contains("[\\p{L}\\p{M}]+"));
        assert!(MAIN_REGEX.contains("\\s+(?!\\S)"));
    }

    fn synthetic_tokenizer_gguf(pre: &str) -> (tempfile::TempDir, GgufFile) {
        use crate::backends::gguf::types::MetaValue;
        use crate::backends::gguf::writer::GgufWriter;

        let mut alphabet = ByteLevel::alphabet().into_iter().collect::<Vec<_>>();
        alphabet.sort_unstable();
        let mut tokens = alphabet
            .into_iter()
            .map(|ch| ch.to_string())
            .collect::<Vec<_>>();
        tokens.extend(["Ġw", "Ġwo", "12", "123", "<｜begin▁of▁sentence｜>"].map(String::from));
        let mut token_types = vec![1_i32; tokens.len()];
        *token_types.last_mut().unwrap() = token_type::CONTROL;
        let kv = vec![
            ("tokenizer.ggml.model", MetaValue::String("gpt2".into())),
            ("tokenizer.ggml.pre", MetaValue::String(pre.into())),
            ("tokenizer.ggml.tokens", MetaValue::ArrayString(tokens)),
            (
                "tokenizer.ggml.token_type",
                MetaValue::ArrayI32(token_types),
            ),
            (
                "tokenizer.ggml.merges",
                MetaValue::ArrayString(["Ġ w", "Ġw o", "1 2", "12 3"].map(String::from).to_vec()),
            ),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.gguf");
        let mut writer = GgufWriter::new(std::fs::File::create(&path).unwrap());
        writer.write_header(0, kv.len() as u64).unwrap();
        for (key, value) in &kv {
            writer.write_metadata_kv(key, value).unwrap();
        }
        writer.pad_to_alignment().unwrap();
        writer.finalize().unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        (dir, gguf)
    }

    #[test]
    fn joyai_llm_pre_type_is_an_exact_alias_of_deepseek_v3() {
        let (_a, deepseek) = synthetic_tokenizer_gguf("deepseek-v3");
        let (_b, joyai) = synthetic_tokenizer_gguf("joyai-llm");
        let deepseek = build_tokenizer_from_gguf(&deepseek).expect("deepseek-v3 pre");
        let joyai = build_tokenizer_from_gguf(&joyai).expect("joyai-llm pre");
        for text in [
            "Hello, world!",
            "Numbers 1 12 123 1234 12345",
            "汉字とカタカナ mixed text",
            "<｜begin▁of▁sentence｜> wow word",
            "e\u{301}lan\n\n punctuation?!",
        ] {
            let expected = deepseek.encode(text, false).unwrap();
            let actual = joyai.encode(text, false).unwrap();
            assert!(!expected.get_ids().is_empty());
            assert_eq!(actual.get_ids(), expected.get_ids(), "{text:?}");
        }
        for refused in ["llama-bpe", "deepseek-llm", "JOYAI-LLM", ""] {
            let (_c, other) = synthetic_tokenizer_gguf(refused);
            let error = build_tokenizer_from_gguf(&other).unwrap_err().to_string();
            assert!(
                error.contains("pre-type must be one of"),
                "{refused:?}: {error}"
            );
        }
    }

    /// ds4's 0731 file (`joyai-llm`) encodes exactly like hf2q's artifact
    /// (`deepseek-v3`): same vocabulary, merges and regex sequence.
    #[test]
    #[ignore = "opens ds4's DeepSeek-V4 GGUF and hf2q's DeepSeek artifact headers"]
    fn ds4_file_tokenizer_matches_hf2q_artifact() {
        let ds4_path = std::env::var("HF2Q_DS4_FILE").expect("set HF2Q_DS4_FILE");
        let hf2q_path = std::env::var("HF2Q_DEEPSEEK4_GGUF").expect("set HF2Q_DEEPSEEK4_GGUF");
        let ds4_gguf = GgufFile::open(std::path::Path::new(&ds4_path)).expect("open ds4 file");
        let hf2q_gguf =
            GgufFile::open(std::path::Path::new(&hf2q_path)).expect("open hf2q artifact");
        assert_eq!(
            ds4_gguf.metadata_string("tokenizer.ggml.pre"),
            Some("joyai-llm")
        );
        let ds4 = build_tokenizer_from_gguf(&ds4_gguf).expect("ds4 tokenizer");
        let hf2q = build_tokenizer_from_gguf(&hf2q_gguf).expect("hf2q tokenizer");
        assert_eq!(ds4.get_vocab(true), hf2q.get_vocab(true));
        let template = crate::core::chat_templates::DEEPSEEK_V4_FLASH_0731;
        for text in [
            "Hello, world!",
            "Numbers 1 12 123 1234 12345",
            "汉字とカタカナ mixed text",
            "<｜begin▁of▁sentence｜><｜User｜>Why?<｜Assistant｜></think>",
            "e\u{301}lan\n\n punctuation?!",
            template,
        ] {
            let expected = hf2q.encode(text, false).unwrap();
            let actual = ds4.encode(text, false).unwrap();
            assert_eq!(
                actual.get_ids(),
                expected.get_ids(),
                "token drift for {text:?}"
            );
        }
    }

    #[test]
    #[ignore = "opens the locally converted official GGUF tokenizer metadata"]
    fn official_embedded_tokenizer_matches_source_json() {
        let gguf_path = std::env::var("HF2Q_DEEPSEEK4_GGUF")
            .expect("set HF2Q_DEEPSEEK4_GGUF to the official converted artifact");
        let source_path = std::env::var("HF2Q_DEEPSEEK4_TOKENIZER_JSON")
            .expect("set HF2Q_DEEPSEEK4_TOKENIZER_JSON to the source tokenizer.json");
        let gguf = GgufFile::open(std::path::Path::new(&gguf_path)).expect("open official GGUF");
        let embedded = build_tokenizer_from_gguf(&gguf).expect("build embedded tokenizer");
        let source = Tokenizer::from_file(source_path).expect("load official tokenizer.json");
        for text in [
            "Hello, world!",
            "Numbers 1 12 123 1234 12345",
            "汉字とカタカナ mixed text",
            "<｜begin▁of▁sentence｜><｜User｜>Why?<｜Assistant｜></think>",
            "e\u{301}lan\n\n punctuation?!",
        ] {
            let expected = source.encode(text, false).expect("source encode");
            let actual = embedded.encode(text, false).expect("embedded encode");
            assert_eq!(
                actual.get_ids(),
                expected.get_ids(),
                "token drift for {text:?}"
            );
        }
        if let Ok(prompt_path) = std::env::var("HF2Q_DEEPSEEK4_RENDERED_PROMPT") {
            let prompt = std::fs::read_to_string(&prompt_path)
                .unwrap_or_else(|error| panic!("read rendered prompt {prompt_path:?}: {error}"));
            if let Ok(request_path) = std::env::var("HF2Q_DEEPSEEK4_REQUEST_JSON") {
                let request_bytes = std::fs::read(&request_path)
                    .unwrap_or_else(|error| panic!("read request {request_path:?}: {error}"));
                let request: crate::serve::api::schema::ChatCompletionRequest =
                    serde_json::from_slice(&request_bytes)
                        .unwrap_or_else(|error| panic!("parse request {request_path:?}: {error}"));
                let template = crate::core::chat_templates::DEEPSEEK_V4_FLASH_0731;
                let rendered = crate::serve::api::engine::render_chat_prompt_with_tools(
                    template,
                    &request.messages,
                    request.tools.as_deref(),
                    crate::serve::template_supports_enable_thinking(template),
                    request.chat_template_kwargs.as_ref(),
                )
                .expect("render request through the hf2q DeepSeek-V4 path");
                if rendered != prompt {
                    let first_mismatch = rendered
                        .as_bytes()
                        .iter()
                        .zip(prompt.as_bytes())
                        .position(|(actual, expected)| actual != expected);
                    let offset = first_mismatch.unwrap_or(rendered.len().min(prompt.len()));
                    let start = offset.saturating_sub(120);
                    let end = offset.saturating_add(240);
                    panic!(
                        "hf2q native render drifted from supplied prompt: hf2q_len={} supplied_len={} first_mismatch={first_mismatch:?} hf2q_context={:?} supplied_context={:?}",
                        rendered.len(),
                        prompt.len(),
                        String::from_utf8_lossy(
                            &rendered.as_bytes()[start.min(rendered.len())..end.min(rendered.len())]
                        ),
                        String::from_utf8_lossy(
                            &prompt.as_bytes()[start.min(prompt.len())..end.min(prompt.len())]
                        ),
                    );
                }
            }
            let expected = source
                .encode(prompt.as_str(), false)
                .expect("source prompt encode");
            let actual = embedded
                .encode(prompt.as_str(), false)
                .expect("embedded prompt encode");
            let first_mismatch = actual
                .get_ids()
                .iter()
                .zip(expected.get_ids())
                .position(|(actual, expected)| actual != expected);
            assert_eq!(
                actual.get_ids(),
                expected.get_ids(),
                "rendered prompt token drift: embedded_len={} source_len={} first_mismatch={first_mismatch:?}",
                actual.len(),
                expected.len()
            );
        }
        let assistant = embedded
            .token_to_id("<｜Assistant｜>")
            .expect("assistant atom exists");
        assert_eq!(assistant, 128_804);
        assert_eq!(
            embedded.decode(&[assistant], false).expect("decode atom"),
            "<｜Assistant｜>",
            "prompt atoms must survive the runtime's skip_special=false decode"
        );
    }
}
