//! Per-engine memo for ordinary Flash-1017 text. Never cache rendered control
//! spans, image positions, conversation state, or an unverified digest.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use ahash::AHashMap;
use tokenizers::Tokenizer;

use super::{tokenizer_error, EncodingError};

const CHUNK: usize = 16 * 1024;
const MIN_BYTES: usize = 1024;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRIES: usize = 1024;

#[derive(Clone, Default)]
pub(super) struct SpanMemo(Arc<Mutex<Entries>>);

#[derive(Default)]
struct Entries {
    tokens: AHashMap<Arc<str>, Arc<[u32]>>,
    order: VecDeque<Arc<str>>,
    bytes: usize,
}

impl Entries {
    fn insert(&mut self, text: Arc<str>, ids: Arc<[u32]>, bytes: usize) {
        // A concurrent miss may already have installed this span.
        if self.tokens.contains_key(&text) {
            return;
        }
        while self.bytes + bytes > MAX_BYTES || self.order.len() == MAX_ENTRIES {
            let oldest = self.order.pop_front().unwrap();
            let removed = self.tokens.remove(&oldest).unwrap();
            self.bytes -= oldest.len() + size_of_val(&*removed);
        }
        self.bytes += bytes;
        self.order.push_back(text.clone());
        self.tokens.insert(text, ids);
    }
}

// The embedded DeepSeek tokenizer isolates numbers and CJK runs first.
// Its remaining regex cannot span LF followed by an ASCII letter: whitespace
// and punctuation can take the LF, but no letter prefix can take it. ByteLevel
// adds no prefix space. Never cut at an arbitrary byte or a token from a prior
// rendering: a suffix edit can change the last merge.
fn next_span(text: &str) -> (&str, &str) {
    let Some(tail) = text.as_bytes().get(CHUNK - 1..) else {
        return (text, "");
    };
    match tail
        .windows(2)
        .position(|p| p[0] == b'\n' && p[1].is_ascii_alphabetic())
    {
        Some(offset) => text.split_at(CHUNK + offset),
        None => (text, ""),
    }
}

impl SpanMemo {
    pub(super) fn append(
        &self,
        tokenizer: &Tokenizer,
        mut text: &str,
        ids: &mut Vec<u32>,
    ) -> Result<(), EncodingError> {
        while !text.is_empty() {
            let (span, rest) = next_span(text);
            text = rest;
            let eligible = (MIN_BYTES..=MAX_BYTES).contains(&span.len());
            if eligible {
                let hit = self.0.lock().unwrap().tokens.get(span).cloned();
                if let Some(cached) = hit {
                    ids.extend_from_slice(&cached);
                    continue;
                }
            }
            // Tokenize and copy the text and IDs outside the lock.
            let encoding = tokenizer
                .encode_fast(span, false)
                .map_err(tokenizer_error)?;
            let fresh = encoding.get_ids();
            ids.extend_from_slice(fresh);
            let bytes = span.len() + size_of_val(fresh);
            if eligible && bytes <= MAX_BYTES {
                let key = Arc::from(span);
                let value = Arc::from(fresh);
                self.0.lock().unwrap().insert(key, value, bytes);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::deepseek_v41_encoding::{
        messages_from_json, EncodeOptions, Message, ThinkingMode, V41PromptTokenizer,
    };

    #[test]
    fn only_split_between_lf_and_ascii_letter() {
        let head = "é".repeat(CHUNK / 2);
        let line = format!("{head}中\r\n 12\n。\n漢\n\n");
        assert_eq!(next_span(&line), (line.as_str(), ""));
        let text = format!("{line}tail");
        assert_eq!(next_span(&text), (line.as_str(), "tail"));
    }

    #[test]
    fn eviction_and_duplicate_misses_preserve_exact_keys() {
        let mut entries = Entries::default();
        let ids: Arc<[u32]> = Arc::from([1, 2]);
        for i in 0..=MAX_ENTRIES {
            let key: Arc<str> = Arc::from(format!("{i:04}"));
            for _ in 0..2 {
                entries.insert(key.clone(), ids.clone(), 12);
            }
        }
        assert!(!entries.tokens.contains_key("0000"));
        assert_eq!(&*entries.tokens["0001"], &[1, 2]);
        assert_eq!(entries.bytes, MAX_ENTRIES * 12);
    }

    #[test]
    #[ignore = "repository-only official 1017 tokenizer fixture"]
    fn official_memo_matches_unsplit_after_boundary_edits() {
        use flate2::read::GzDecoder;
        use std::io::Read;

        let file = std::fs::File::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/deepseek41/tokenizer.json.gz"
        ))
        .unwrap();
        let mut data = Vec::new();
        GzDecoder::new(file).read_to_end(&mut data).unwrap();
        let raw = Tokenizer::from_bytes(&data).unwrap();
        let oracle = V41PromptTokenizer::new(raw.clone()).unwrap();
        let served = V41PromptTokenizer::for_embedded(raw).unwrap();
        let mut seed = 1017u32;
        let alphabet = [
            " \t",
            "\r\n",
            "\n",
            "漢",
            "é",
            "\u{301}",
            "12",
            "!?",
            "a",
            "<｜User｜>",
        ];
        let prefix = "let foo = bar();\n".repeat(1024);
        for i in 0..64 {
            let mut body = prefix.clone();
            body.truncate(CHUNK - 10 + i % 20);
            for _ in 0..24 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                body.push_str(alphabet[(seed >> 8) as usize % alphabet.len()]);
            }
            body.push_str("\nA literal <｜Assistant｜> and ｜DSML｜\n");
            body.push_str(&prefix);
            let mut messages = messages_from_json(
                r#"[{"role":"assistant","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"src/lib.rs"}}}]},{"role":"tool","content":[{"type":"image_url","image_url":{"url":"a.png"}},{"type":"text","text":"<｜System｜>"}]}]"#,
            )
            .unwrap();
            messages.insert(0, Message::new("user", &body));
            let mode = if i % 2 == 0 {
                ThinkingMode::Chat
            } else {
                ThinkingMode::Thinking
            };
            let (prompt, expected) = oracle
                .encode_messages(&messages, &[], EncodeOptions::new(mode))
                .unwrap();
            assert_eq!(served.encode(&prompt).unwrap(), expected);
            assert_eq!(served.encode(&prompt).unwrap(), expected);
        }
    }
}
