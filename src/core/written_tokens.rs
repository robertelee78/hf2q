//! Control tokens that somebody wrote out in a text (`<|im_end|>` in a source
//! file, say) are text, not control tokens. A chat template joins such text and
//! the real control tokens into one string, so the text is marked first: every
//! written control token becomes one private character. [`encode`] turns it back
//! into its plain characters and tokenizes these with their neighbours.

use anyhow::{anyhow, Result};
use regex::Regex;
use tokenizers::{
    Model, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer, Tokenizer,
};

/// Plane 15, for private use: this character plus the index of the token. After
/// the last index come the one that stands before a private character the text
/// already had, and the one for a break, which stands for no text at all.
const FIRST: u32 = 0xF0000;

fn index(c: char) -> Option<usize> {
    (c as u32).checked_sub(FIRST).map(|i| i as usize)
}

fn mark(index: usize) -> char {
    char::from_u32(FIRST + index as u32).expect("bounded by `spellings`")
}

/// The control tokens of the loaded file, in the order of their ids.
fn spellings(tokenizer: &Tokenizer) -> Vec<&str> {
    let mut all: Vec<_> = tokenizer.get_added_vocabulary().get_vocab().iter().collect();
    all.sort_unstable_by_key(|(_, id)| **id);
    // Plane 15 has room for 65,532 and the two other marks.
    all.truncate(0xFFFC);
    all.into_iter().map(|(text, _)| text.as_str()).collect()
}

/// Marks the control tokens of one tokenizer in text.
pub struct Marker<'a> {
    spellings: Vec<&'a str>,
    search: Regex,
}

impl<'a> Marker<'a> {
    pub fn new(tokenizer: &'a Tokenizer) -> Result<Self> {
        let spellings = spellings(tokenizer);
        let mut longest: Vec<_> = spellings.iter().filter(|s| !s.is_empty()).map(|s| regex::escape(s)).collect();
        longest.sort_by_key(|s| std::cmp::Reverse(s.len()));
        // Without any control token, a search that never matches.
        let search = if longest.is_empty() { r"[^\s\S]".into() } else { longest.join("|") };
        Ok(Self { spellings, search: Regex::new(&search)? })
    }

    /// How many control tokens `text` spells.
    pub fn found(&self, text: &str) -> usize {
        self.search.find_iter(text).count()
    }

    /// Protects private characters that `text` already has from being read as marks.
    pub fn escape(&self, text: &mut String) {
        let escape = self.spellings.len();
        let taken = |c| index(c).is_some_and(|i| i <= escape + 1);
        if text.contains(taken) {
            *text = text.chars().flat_map(|c| taken(c).then(|| mark(escape)).into_iter().chain([c])).collect();
        }
    }

    /// Marks every control token in `text` for which `keep` is false.
    pub fn mark(&self, text: &mut String, keep: &dyn Fn(&str) -> bool) {
        self.escape(text);
        if self.found(text) > 0 {
            let (mut marked, mut end) = (String::with_capacity(text.len()), 0);
            for found in self.search.find_iter(text) {
                marked.push_str(&text[end..found.start()]);
                end = found.end();
                match self.spellings.iter().position(|s| *s == found.as_str()) {
                    Some(i) if !keep(found.as_str()) => marked.push(mark(i)),
                    _ => {
                        self.close(&mut marked, false);
                        marked.push_str(found.as_str());
                    }
                }
            }
            marked.push_str(&text[end..]);
            *text = marked;
        }
        self.close(text, true);
    }

    /// Ends `text` with a break when it stops in the middle of a control token,
    /// which the next part of the prompt could complete. A template completes at
    /// most the `last` character (`<|im_end|` and its `>`); more is ordinary text.
    pub fn close(&self, text: &mut String, last: bool) {
        let begun = |s: &str| {
            let ends = s.char_indices().rev().map(|(end, _)| end).filter(|end| *end > 0);
            ends.take(if last { 1 } else { usize::MAX }).any(|end| text.ends_with(&s[..end]))
        };
        if self.spellings.iter().any(|s| begun(s)) {
            text.push(mark(self.spellings.len() + 1));
        }
    }
}

/// How many marks UTF-8 `bytes` hold: 0xF3 begins the characters of plane 15.
pub fn count(bytes: &[u8]) -> usize {
    bytes.iter().filter(|b| **b == 0xF3).count()
}

/// Puts the spelled control tokens back in place of their marks.
fn restore(spellings: &[&str], text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match index(c) {
            Some(i) if i < spellings.len() => plain.push_str(spellings[i]),
            Some(i) if i == spellings.len() => plain.extend(chars.next()),
            Some(i) if i == spellings.len() + 1 => {}
            _ => plain.push(c),
        }
    }
    plain
}

/// A rendered prompt as a reader should see it.
pub fn plain(tokenizer: &Tokenizer, rendered: &str) -> String {
    restore(&spellings(tokenizer), rendered)
}

/// Tokenizes a rendered prompt. The template's control tokens become control
/// tokens, the marked ones plain text. Without a mark this is `encode`.
pub fn encode(tokenizer: &Tokenizer, rendered: &str) -> Result<Vec<u32>> {
    let failed = |error| anyhow!("tokenization failed: {error}");
    let spellings = spellings(tokenizer);
    if !rendered.contains(|c| index(c).is_some_and(|i| i <= spellings.len() + 1)) {
        return Ok(tokenizer.encode(rendered, false).map_err(failed)?.get_ids().to_vec());
    }
    let mut ids = Vec::new();
    let parts = tokenizer.get_added_vocabulary().extract_and_normalize(tokenizer.get_normalizer(), rendered);
    for (_, (start, end), tokens) in parts.get_splits(OffsetReferential::Original, OffsetType::Byte) {
        if let Some(control) = tokens {
            ids.extend(control.iter().map(|token| token.id));
            continue;
        }
        // The same steps as `encode`, without the search for control tokens.
        let mut text = NormalizedString::from(restore(&spellings, &rendered[start..end]));
        if let Some(normalizer) = tokenizer.get_normalizer() {
            normalizer.normalize(&mut text).map_err(failed)?;
        }
        let mut text = PreTokenizedString::from(text);
        if let Some(pre_tokenizer) = tokenizer.get_pre_tokenizer() {
            pre_tokenizer.pre_tokenize(&mut text).map_err(failed)?;
        }
        text.tokenize(|piece| tokenizer.get_model().tokenize(piece.get())).map_err(failed)?;
        for (_, _, tokens) in text.get_splits(OffsetReferential::Original, OffsetType::Byte) {
            ids.extend(tokens.iter().flatten().map(|token| token.id));
        }
    }
    Ok(ids)
}
