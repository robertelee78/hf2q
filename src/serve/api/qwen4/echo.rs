//! Agents repeat what they have read: a file they edit, a path, their own
//! code. When the last tokens stand earlier in the conversation, what followed
//! them there is proposed as what comes next.
use crate::input::config_parser::qwen4::{IMAGE_ID, VIDEO_ID};
use std::collections::HashMap;

/// Tokens that must agree.
const MATCH: usize = 8;

#[derive(Default)]
pub(super) struct Echo {
    tokens: Vec<u32>,
    /// Hash of MATCH tokens, and where the text after them starts.
    seen: HashMap<u64, usize>,
    /// The earlier place that continues the last tokens.
    at: Option<usize>,
}

impl Echo {
    pub fn new(prompt: &[u32]) -> Self {
        let mut echo = Self::default();
        prompt.iter().for_each(|&id| echo.push(id));
        echo
    }

    pub fn push(&mut self, id: u32) {
        self.tokens.push(id);
        let end = self.tokens.len();
        self.at = None;
        if let Some(last) = self.tokens.last_chunk::<MATCH>() {
            let hash = last.iter().fold(0u64, |h, &id| {
                (h.rotate_left(5) ^ u64::from(id)).wrapping_mul(0x517c_c1b7_2722_0a95)
            });
            let at = self.seen.insert(hash, end);
            self.at = at.filter(|&at| self.tokens[at - MATCH..at] == last[..]);
        }
    }

    pub fn next(&self, most: usize) -> Vec<u32> {
        let from = self.at.map_or(&[][..], |at| &self.tokens[at..]);
        let text = from.iter().take_while(|&&id| id != IMAGE_ID && id != VIDEO_ID);
        text.take(most).copied().collect()
    }
}
