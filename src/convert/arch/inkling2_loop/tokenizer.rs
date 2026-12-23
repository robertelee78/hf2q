//! Pinned runtime ranks and controls alongside the interoperable display vocabulary.
use crate::backends::gguf::types::MetaValue as M;
use crate::core::inkling_encoding::{asset, InklingTokenizer, EOS, ORDINARY, TOKENS};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Tokenizer {
    model: Model,
    added_tokens: Vec<Special>,
    pre_tokenizer: serde_json::Value,
}
#[derive(Deserialize)]
struct Model {
    vocab: std::collections::HashMap<String, u32>,
    merges: Vec<[String; 2]>,
}
#[derive(Deserialize)]
struct Special {
    id: u32,
    content: String,
}

impl InklingTokenizer {
    /// Export the local tokenizer as ordinary GGUF, without C2 asset authentication.
    pub(crate) fn public_gguf_metadata(root: &Path) -> Result<super::Metadata> {
        use serde_json::Value;
        let read = |name: &str| -> Result<Vec<u8>> {
            crate::core::bounded_file::read_bounded_regular_nofollow(
                &crate::convert::source_reader::inkling2_loop::real(&root.join(name)), 128 << 20,
            )?.with_context(|| format!("missing Inkling export input {name}"))
        };
        let tokenizer: Value = serde_json::from_slice(&read("tokenizer.json")?)?;
        let config: Value = serde_json::from_slice(&read("config.json")?)?;
        let tokenizer_config: Value = serde_json::from_slice(&read("tokenizer_config.json")?)?;
        let text_config = config.get("text_config").unwrap_or(&config);
        let count = text_config["unpadded_vocab_size"].as_u64()
            .context("missing Inkling unpadded_vocab_size")?;
        ensure!(count == u64::from(TOKENS), "unsupported Inkling vocabulary size {count}");
        let mut tokens = vec![String::new(); count as usize];
        let mut types = vec![5; count as usize];
        for (text, id) in tokenizer["model"]["vocab"].as_object()
            .context("missing Inkling BPE vocabulary")?
        {
            let id = id.as_u64().context("invalid Inkling vocabulary ID")? as usize;
            ensure!(id < tokens.len() && types[id] == 5, "invalid or duplicate Inkling vocabulary ID {id}");
            tokens[id] = text.clone();
            types[id] = 1;
        }
        for token in tokenizer["added_tokens"].as_array().context("missing Inkling added_tokens")? {
            let id = token["id"].as_u64().context("invalid Inkling added token ID")? as usize;
            ensure!(id < tokens.len(), "Inkling added token ID outside vocabulary: {id}");
            let text = token["content"].as_str().context("missing Inkling added token text")?;
            ensure!(types[id] == 5 || tokens[id] == text, "conflicting Inkling added token ID {id}");
            tokens[id] = text.into();
            types[id] = if id < ORDINARY as usize { 1 }
                else if token["special"].as_bool().unwrap_or(false) { 3 } else { 4 };
        }
        ensure!(types.iter().all(|kind| *kind != 5), "incomplete Inkling vocabulary");
        let merges = tokenizer["model"]["merges"].as_array()
            .context("missing ordered Inkling BPE merges")?
            .iter().map(|merge| -> Result<String> {
                if let Some(text) = merge.as_str() {
                    return Ok(text.into());
                }
                let pair = merge.as_array().context("invalid Inkling BPE merge")?;
                ensure!(pair.len() == 2, "invalid Inkling BPE merge pair");
                Ok(format!("{} {}", pair[0].as_str().context("invalid merge token")?,
                    pair[1].as_str().context("invalid merge token")?))
            }).collect::<Result<Vec<_>>>()?;
        let eos = config["eos_token_id"].as_u64().context("missing Inkling eos_token_id")?;
        ensure!(eos < count && types[eos as usize] == 3, "Inkling EOS is not a control token");
        let mut fields = vec![
            ("tokenizer.ggml.model", M::String("gpt2".into())),
            ("tokenizer.ggml.pre", M::String("inkling2".into())),
            ("tokenizer.ggml.merges", M::ArrayString(merges)),
            ("tokenizer.ggml.add_bos_token", M::Bool(false)),
            ("tokenizer.ggml.add_space_prefix", M::Bool(false)),
            ("tokenizer.ggml.eos_token_id", M::U32(eos as u32)),
            ("tokenizer.ggml.eot_token_id", M::U32(eos as u32)),
        ];
        for (source, key) in [
            ("bos", "tokenizer.ggml.bos_token_id"),
            ("pad", "tokenizer.ggml.padding_token_id"),
            ("unk", "tokenizer.ggml.unknown_token_id"),
        ] {
            let id_key = format!("{source}_token_id");
            let token_key = format!("{source}_token");
            let token = &tokenizer_config[&token_key];
            let text = token.as_str().or_else(|| token["content"].as_str());
            let id = config[&id_key].as_u64()
                .or_else(|| tokenizer_config[&id_key].as_u64())
                .or_else(|| text.and_then(|text| tokens.iter().position(|value| value == text).map(|id| id as u64)));
            if let Some(id) = id {
                ensure!(id < count, "Inkling {source} token ID outside vocabulary");
                fields.push((key, M::U32(id as u32)));
            }
        }
        if root.join("chat_template.jinja").try_exists()? {
            fields.push(("tokenizer.chat_template", M::String(String::from_utf8(read("chat_template.jinja")?)?)));
        } else if let Some(template) = tokenizer_config["chat_template"].as_str() {
            fields.push(("tokenizer.chat_template", M::String(template.into())));
        }
        fields.push(("tokenizer.ggml.tokens", M::ArrayString(tokens)));
        fields.push(("tokenizer.ggml.token_type", M::ArrayI32(types)));
        Ok(fields)
    }

    /// Export the pinned display vocabulary and original template, not an executable renderer.
    pub fn gguf_metadata(root: &Path) -> Result<super::Metadata> {
        let Tokenizer {
            model,
            added_tokens,
            pre_tokenizer,
        } = serde_json::from_slice(&asset(root, "tokenizer.json")?)?;
        let pattern = pre_tokenizer["pretokenizers"][0]["pattern"]["Regex"]
            .as_str()
            .context("missing Inkling splitter")?;
        let text = |name| -> Result<M> { Ok(M::String(String::from_utf8(asset(root, name)?)?)) };
        ensure!(
            model.vocab.len() == ORDINARY as usize
                && added_tokens.len() == (TOKENS - ORDINARY) as usize,
            "wrong Inkling vocabulary"
        );
        let mut tokens = vec![String::new(); TOKENS as usize];
        for (text, id) in model.vocab {
            tokens[id as usize] = text;
        }
        for token in added_tokens {
            tokens[token.id as usize] = token.content;
        }
        let merges = model
            .merges
            .into_iter()
            .map(|[mut a, b]| {
                a.push(' ');
                a.push_str(&b);
                a
            })
            .collect();
        let mut types = vec![1; ORDINARY as usize];
        types.resize(TOKENS as usize, 3);
        Ok(vec![
            ("tokenizer.inkling2.ranks", text("tiktoken/tokenizer.model")?),
            ("tokenizer.inkling2.config", text("tokenizer_config.json")?),
            ("tokenizer.inkling2.pattern", M::String(pattern.into())),
            ("tokenizer.inkling2.special_tokens", text("special_tokens_map.json")?),
            ("inkling2_loop.generation_config", text("generation_config.json")?),
            ("tokenizer.ggml.model", M::String("gpt2".into())),
            // H's 153-token classifier digest 5635e1c8… selects inkling2 at P.
            ("tokenizer.ggml.pre", M::String("inkling2".into())),
            ("tokenizer.ggml.tokens", M::ArrayString(tokens)),
            ("tokenizer.ggml.token_type", M::ArrayI32(types)),
            ("tokenizer.ggml.merges", M::ArrayString(merges)),
            ("tokenizer.ggml.add_bos_token", M::Bool(false)),
            ("tokenizer.ggml.add_space_prefix", M::Bool(false)),
            ("tokenizer.ggml.eos_token_id", M::U32(EOS)),
            ("tokenizer.ggml.eot_token_id", M::U32(EOS)),
            ("tokenizer.ggml.padding_token_id", M::U32(199999)),
            ("tokenizer.chat_template", text("chat_template.jinja")?),
        ])
    }
}

#[test]
#[ignore = "requires ADR-070 H tokenizer and template"]
fn exported_gguf_matches_h_vocabulary_merges_and_stop_policy() -> Result<()> {
    use mlx_native::gguf::{GgufFile, MetadataValue as V};
    let root = std::path::PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(
        file.path(),
        super::emit(&InklingTokenizer::gguf_metadata(&root)?)?,
    )?;
    let gguf = GgufFile::open(file.path())?;
    let source: serde_json::Value = serde_json::from_slice(&asset(&root, "tokenizer.json")?)?;
    let Some(V::Array(tokens)) = gguf.metadata("tokenizer.ggml.tokens") else {
        panic!("no tokens")
    };
    assert_eq!(tokens.len(), 200058);
    for (text, id) in source["model"]["vocab"].as_object().unwrap() {
        assert!(matches!(&tokens[id.as_u64().unwrap() as usize],V::String(s) if s==text));
    }
    for control in source["added_tokens"].as_array().unwrap() {
        assert!(
            matches!(&tokens[control["id"].as_u64().unwrap() as usize],V::String(s) if control["content"]==s.as_str())
        );
    }
    let Some(V::Array(merges)) = gguf.metadata("tokenizer.ggml.merges") else {
        panic!("no merges")
    };
    assert_eq!(merges.len(), 424413);
    for (wire, pair) in merges
        .iter()
        .zip(source["model"]["merges"].as_array().unwrap())
    {
        let V::String(m) = wire else {
            panic!("not a BPE pair")
        };
        assert_eq!(
            m.split_once(' '),
            Some((pair[0].as_str().unwrap(), pair[1].as_str().unwrap()))
        );
    }
    assert!(matches!(gguf.metadata("tokenizer.ggml.pre"),Some(V::String(s)) if s=="inkling2"));
    assert!(matches!(
        gguf.metadata("tokenizer.ggml.eos_token_id"),
        Some(V::Uint32(200006))
    ));
    let ranks = asset(&root, "tiktoken/tokenizer.model")?;
    assert!(matches!(gguf.metadata("tokenizer.inkling2.ranks"), Some(V::String(s)) if s.as_bytes() == ranks));
    assert_eq!(
        gguf.metadata_string("tokenizer.inkling2.pattern"),
        source["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].as_str()
    );
    let template = asset(&root, "chat_template.jinja")?;
    assert!(
        matches!(gguf.metadata("tokenizer.chat_template"),Some(V::String(s)) if s.as_bytes()==template)
    );
    Ok(())
}
