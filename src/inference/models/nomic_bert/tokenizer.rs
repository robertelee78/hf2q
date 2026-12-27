//! nomic-bert tokenizer.
//!
//! nomic-bert GGUFs ship the same WordPiece (WPM) vocab format that
//! BERT uses — `tokenizer.ggml.model = "bert"`, `▁`-prefixed
//! word-starter pieces, bare continuation pieces (per the peer's WPM
//! tokenizer routine). The
//! `bert::tokenizer::BertWpmTokenizer` is a byte-for-byte port of that
//! routine and is reused as-is.
//!
//! This module exists as a thin re-export so the nomic_bert lane has a
//! self-contained `tokenizer::*` namespace (parallel to
//! `bert::tokenizer::*`) — handler code shouldn't need to know that
//! nomic delegates to BERT internally.

#![allow(dead_code)]

use std::path::Path;

use anyhow::{anyhow, Result};
use mlx_native::gguf::GgufFile;

pub use crate::inference::models::bert::tokenizer::{BertVocab, BertWpmTokenizer};

/// Build a `BertWpmTokenizer` for a nomic-bert GGUF. Opens the GGUF,
/// pulls the WPM vocab via `BertVocab::from_gguf`, and constructs a
/// `BertWpmTokenizer` over it.
///
/// Errors when the file can't be opened, the GGUF lacks the
/// `tokenizer.ggml.*` keys the BERT-family loader expects, or the
/// special-token resolver can't find `[CLS]`/`[SEP]`. Forwarding the
/// underlying error verbatim so the failure surface matches the bge /
/// mxbai lane.
pub fn build_nomic_wordpiece_tokenizer(gguf_path: &Path) -> Result<BertWpmTokenizer> {
    let gguf = GgufFile::open(gguf_path)
        .map_err(|e| anyhow!("open nomic GGUF '{}': {e}", gguf_path.display()))?;
    let vocab = BertVocab::from_gguf(&gguf)
        .map_err(|e| anyhow!("parse nomic-bert WPM vocab from GGUF: {e}"))?;
    Ok(BertWpmTokenizer::new(&vocab))
}
