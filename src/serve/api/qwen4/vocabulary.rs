use crate::core::qwen4_encoding::{space, Qwen4Tokenizer, BASE, CALL, END_THINK, THINK, VOCAB};
use crate::core::written::Written;
use crate::inference::models::qwen4exp::cache::Token;
use crate::input::config_parser::qwen4::{IMAGE_ID, VIDEO_ID};
use crate::serve::api::grammar::{
    parse_with_token_resolver,
    request::{RequestVocabulary, Resolution},
    Grammar, GretType, ParseError,
};
use anyhow::Result;
use std::sync::Arc;

/// Built once from verified E1 ranks, never from display strings or a
/// compatibility export. Keep even pieces which cannot stand alone as UTF-8.
pub(super) struct Vocabulary {
    pub tokenizer: Qwen4Tokenizer,
    pub bytes: Arc<Vec<Vec<u8>>>,
    pub nul: Vec<usize>,
    /// Pieces that end in white space.
    pub spaced: Vec<usize>,
    /// The tokens of the answers so far.
    pub written: Written,
}

impl Vocabulary {
    pub fn new(tokenizer: Qwen4Tokenizer) -> Result<Self> {
        let bytes = (0..VOCAB)
            .map(|id| tokenizer.decode_bytes(&[id]))
            .collect::<Result<Vec<_>>>()?;
        let nul = bytes[..BASE as usize]
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.contains(&0).then_some(i))
            .collect();
        let spaced = bytes[..BASE as usize]
            .iter()
            .enumerate()
            .filter_map(|(i, b)| std::str::from_utf8(b).ok()?.ends_with(space).then_some(i))
            .collect();
        Ok(Self {
            tokenizer,
            bytes: Arc::new(bytes),
            nul,
            spaced,
            written: Written::default(),
        })
    }
}

impl Vocabulary {
    /// Keep the tokens of the answers in `rows` that start at `from` or later.
    pub fn learn(&self, rows: &[Token], from: usize) {
        let ids: Vec<_> = rows.iter().map(|t| t.id).collect();
        let row = |t: &Token| if matches!(t.id, IMAGE_ID | VIDEO_ID) { t.media } else { t.id };
        let rows: Vec<_> = rows.iter().map(row).collect();
        let opens = |id| matches!(id, THINK | END_THINK | CALL);
        self.written.learn(&self.tokenizer, opens, &ids, &rows, from);
    }
}

impl RequestVocabulary for Vocabulary {
    fn resolve(&self, text: &str) -> Result<Resolution, String> {
        // Generation controls can never be requested as output data, even
        // by a textual grammar terminal or a lazy token trigger.
        if self.bytes[BASE as usize..]
            .iter()
            .any(|b| b == text.as_bytes())
        {
            return Err("Qwen4 protocol token is not ordinary output".into());
        }
        let ids = self.tokenizer.ordinary(text).map_err(|e| e.to_string())?;
        Ok(match ids.as_slice() {
            [id] => Resolution::Single(*id),
            _ => Resolution::Other(ids.len()),
        })
    }

    fn contains_id(&self, id: u32) -> bool {
        id < BASE && !self.bytes[id as usize].contains(&0)
    }

    fn validate_ids(&self, grammar: &Grammar) -> Result<(), ParseError> {
        for element in grammar.rules.iter().flatten() {
            let valid = match element.ty {
                GretType::Token => self.contains_id(element.value),
                GretType::TokenNot | GretType::TokenSetMember => element.value < VOCAB,
                _ => true,
            };
            if !valid {
                return Err(ParseError {
                    offset: 0,
                    message: format!("invalid Qwen4 output token {}", element.value),
                });
            }
        }
        Ok(())
    }

    fn parse_grammar(&self, source: &str) -> Result<Grammar, ParseError> {
        let grammar = parse_with_token_resolver(source, |text| match self.resolve(text)? {
            Resolution::Single(id) => Ok(id),
            Resolution::Other(n) => Err(format!("expected one Qwen4 token, resolved {n}")),
        })?;
        self.validate_ids(&grammar)?;
        Ok(grammar)
    }
}
