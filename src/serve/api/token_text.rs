//! Raw vocabulary bytes and UTF-8-safe incremental token text (#553).
//!
//! `Tokenizer::decode(&[id])` is lossy for tokens that carry only part of a
//! UTF-8 code point: a byte-fallback piece such as Gemma's `<0x82>`, or a
//! byte-level BPE piece holding an incomplete sequence, renders as U+FFFD.
//! The grammar mask and logprobs need the bytes the token really contributes,
//! and per-token text emission must hold an incomplete code point back until
//! the token that completes it arrives.

use tokenizers::decoders::DecoderWrapper;
use tokenizers::Tokenizer;

use super::registry::partial_marker;
use crate::core::tokenizer_adapter::byte_level_byte;

/// The part of `text` behind `sent` that may be shown now, and whether a stop
/// string ends the answer. `text` is cut before the earliest stop; an ending
/// that could still become one is held back until the next call.
pub(crate) fn visible_until_stop(
    text: &mut String,
    sent: &mut usize,
    stops: &[String],
) -> (String, bool) {
    let stops = || stops.iter().filter(|stop| !stop.is_empty());
    let hit = find_stop(&text[*sent..], stops());
    if let Some(at) = hit {
        text.truncate(*sent + at);
    }
    let end = if hit.is_some() {
        text.len()
    } else {
        *sent + before_partial_stop(&text[*sent..], stops())
    };
    let visible = text[*sent..end].to_owned();
    *sent = end;
    (visible, hit.is_some())
}

/// Whether `text` holds a stop string; cuts it right before the earliest one.
pub(crate) fn cut_at_stop(text: &mut String, stops: &[String]) -> bool {
    let at = find_stop(text, stops.iter().filter(|stop| !stop.is_empty()));
    if let Some(at) = at {
        text.truncate(at);
    }
    at.is_some()
}

/// The marks that the readers of an answer look for in its text, as far as a
/// vocabulary has them as one token. `｜DSML｜` begins every tag of a DeepSeek call.
pub(crate) const MARKS: [&str; 14] = [
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|turn>",
    "<turn|>",
    "<|\"|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "｜DSML｜",
];

/// Stands inside a mark that the model wrote out in ordinary tokens, so that no
/// reader takes it for the real one. Neither is a character for use in text.
const WRITTEN: &str = "\u{FFFF}\u{FFFE}";

/// An answer's text as the client gets it.
pub(crate) fn without_written(text: String) -> String {
    if text.contains(WRITTEN) {
        text.replace(WRITTEN, "")
    } else {
        text
    }
}

/// Where the first of `stops` begins in `text`, as the client would see it.
pub(crate) fn find_stop<'a>(text: &str, stops: impl Iterator<Item = &'a String> + Clone) -> Option<usize> {
    let find = |text: &str| stops.clone().filter_map(|stop| text.find(stop.as_str())).min();
    if !text.contains(WRITTEN) {
        return find(text);
    }
    find(&without_written(text.to_owned())).map(|at| place(text, at))
}

/// Where an ending begins that could still become one of `stops`.
pub(crate) fn before_partial_stop<'a>(text: &str, stops: impl Iterator<Item = &'a String>) -> usize {
    let longest = |text: &str| stops.map(|stop| partial_marker(text, stop)).max().unwrap_or(0);
    if !text.contains(WRITTEN) {
        return text.len() - longest(text);
    }
    let shown = without_written(text.to_owned());
    place(text, shown.len() - longest(&shown))
}

/// The place in `text` of byte `at` of what the client sees.
fn place(text: &str, mut at: usize) -> usize {
    let mut from = 0;
    while let Some(n) = text[from..].find(WRITTEN).filter(|&n| n < at) {
        from += n + WRITTEN.len();
        at -= n;
    }
    from + at
}

/// The bytes token `token` contributes to the output stream.
///
/// Equal to `tokenizer.decode(&[token], false)` whenever that rendering is
/// lossless. When it contains U+FFFD and the decoder chain maps the
/// vocabulary piece to raw bytes (`ByteFallback` `<0xHH>` pieces or
/// `ByteLevel` pieces), those raw bytes are returned instead, so a lone
/// continuation byte stays the invalid byte it is rather than the valid
/// character U+FFFD. A piece that literally spells U+FFFD keeps its text.
pub(crate) fn token_raw_bytes(tokenizer: &Tokenizer, token: u32) -> Vec<u8> {
    let text = tokenizer.decode(&[token], false).unwrap_or_default();
    if !text.contains(char::REPLACEMENT_CHARACTER) {
        return text.into_bytes();
    }
    raw_piece_bytes(tokenizer, token).unwrap_or_else(|| text.into_bytes())
}

/// The grammar mask's per-vocab byte table: entry `id` is
/// [`token_raw_bytes`] of `id` for every id below `vocab_size`. An id the
/// tokenizer cannot decode yields empty bytes, which the mask treats as an
/// unprintable special token.
pub(crate) fn token_bytes_table(tokenizer: &Tokenizer, vocab_size: usize) -> Vec<Vec<u8>> {
    (0..vocab_size)
        .map(|id| token_raw_bytes(tokenizer, id as u32))
        .collect()
}

fn raw_piece_bytes(tokenizer: &Tokenizer, token: u32) -> Option<Vec<u8>> {
    let decoder = tokenizer.get_decoder()?;
    let piece = tokenizer.id_to_token(token)?;
    if decoder_contains(decoder, &|d| matches!(d, DecoderWrapper::ByteFallback(_))) {
        // Mirrors `ByteFallback::decode_chain`: exactly `<0xHH>`.
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                return Some(vec![byte]);
            }
        }
        return None;
    }
    if decoder_contains(decoder, &|d| matches!(d, DecoderWrapper::ByteLevel(_))) {
        // Mirrors `ByteLevel::decode_chain`: every char maps to one byte,
        // otherwise the piece contributes its own UTF-8 bytes.
        return piece.chars().map(byte_level_byte).collect();
    }
    None
}

fn decoder_contains(decoder: &DecoderWrapper, wanted: &dyn Fn(&DecoderWrapper) -> bool) -> bool {
    match decoder {
        DecoderWrapper::Sequence(sequence) => sequence
            .get_decoders()
            .iter()
            .any(|inner| decoder_contains(inner, wanted)),
        other => wanted(other),
    }
}

/// Incremental token-to-text decoder that never splits a UTF-8 code point.
///
/// `push` returns the text that became final with this token: tokens whose
/// bytes start a multi-byte character yield nothing until the character is
/// complete, and bytes that can never form a character become U+FFFD exactly
/// as `String::from_utf8_lossy` would render them. Unary text is the
/// concatenation of every `push` result plus `finish`; SSE emits each `push`
/// result as its fragment.
#[derive(Clone, Debug, Default)]
pub(crate) struct TokenTextDecoder {
    pending: Vec<u8>,
    /// The end of the text since the last real mark, no longer than a mark.
    recent: String,
}

impl TokenTextDecoder {
    /// The text of a whole answer, read as if it came token by token.
    pub(crate) fn all(tokenizer: &Tokenizer, tokens: &[u32]) -> String {
        let mut decoder = Self::default();
        let mut text: String = tokens.iter().map(|&token| decoder.push(tokenizer, token)).collect();
        text.push_str(&decoder.finish());
        text
    }

    /// The text of the next token. A mark that arrives as its own token is
    /// real. One spelled by several tokens is text, about a mark or in a file
    /// that the model writes, and gets [`WRITTEN`] before its last character.
    pub(crate) fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> String {
        let mut text = self.decode(tokenizer, token);
        if MARKS.contains(&text.as_str()) {
            self.recent.clear();
            return text;
        }
        let before = self.recent.len();
        self.recent.push_str(&text);
        if text.contains(['>', '｜']) {
            let mut written = Vec::new();
            for mark in MARKS {
                let last = mark.len() - mark.chars().next_back().map_or(0, char::len_utf8);
                // One token that holds more than a whole mark keeps it real.
                let found = self.recent.match_indices(mark).map(|(start, _)| start);
                let ends = found.filter(|&start| start < before).map(|start| start + last);
                let mut new = ends.filter(|&at| at >= before).peekable();
                if new.peek().is_some() && tokenizer.token_to_id(mark).is_some() {
                    written.extend(new.map(|at| at - before));
                }
            }
            written.sort_unstable();
            for at in written.into_iter().rev() {
                text.insert_str(at, WRITTEN);
            }
        }
        let longest = MARKS.iter().map(|mark| mark.len()).max().unwrap_or(0);
        let mut old = self.recent.len().saturating_sub(longest);
        while !self.recent.is_char_boundary(old) {
            old += 1;
        }
        self.recent.drain(..old);
        text
    }

    fn decode(&mut self, tokenizer: &Tokenizer, token: u32) -> String {
        let bytes = token_raw_bytes(tokenizer, token);
        if self.pending.is_empty() {
            match String::from_utf8(bytes) {
                Ok(text) => return text,
                Err(error) => self.pending = error.into_bytes(),
            }
        } else {
            self.pending.extend_from_slice(&bytes);
        }
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    return text;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    text.push_str(
                        std::str::from_utf8(&self.pending[..valid])
                            .expect("prefix up to valid_up_to is UTF-8"),
                    );
                    match error.error_len() {
                        None => {
                            self.pending.drain(..valid);
                            return text;
                        }
                        Some(invalid) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..valid + invalid);
                        }
                    }
                }
            }
        }
    }

    /// Flush a held-back incomplete sequence at end of generation.
    pub(crate) fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }

    /// Drop held-back bytes when the caller replaces or truncates the text
    /// (stop string, grammar-dead re-decode).
    pub(crate) fn discard(&mut self) {
        self.pending.clear();
        self.recent.clear();
    }
}

#[cfg(test)]
#[path = "token_text_tests.rs"]
mod tests;
