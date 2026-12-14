//! HF display vocabulary and original template for GGUF interoperability only.
use crate::backends::gguf::types::MetaValue as M;
use crate::core::inkling_encoding::{asset, InklingTokenizer, EOS, ORDINARY, TOKENS};
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Tokenizer {
    model: Model,
    added_tokens: Vec<Special>,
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
    /// Export the pinned display vocabulary and original template, not an executable renderer.
    pub fn gguf_metadata(root: &Path) -> Result<super::Metadata> {
        let Tokenizer {
            model,
            added_tokens,
        } = serde_json::from_slice(&asset(root, "tokenizer.json")?)?;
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
            (
                "tokenizer.chat_template",
                M::String(String::from_utf8(asset(root, "chat_template.jinja")?)?),
            ),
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
    let template = asset(&root, "chat_template.jinja")?;
    assert!(
        matches!(gguf.metadata("tokenizer.chat_template"),Some(V::String(s)) if s.as_bytes()==template)
    );
    Ok(())
}
