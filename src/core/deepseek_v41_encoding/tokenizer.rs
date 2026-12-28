//! Native V4.1 span-aware token encoding; no 0731 dispatch or serving admission.
//!
//! Flash-1214 `tokenize_prompt` semantics, using the owned tokenizer approach
//! from deepseek-recipe 935817c66f5d6e64838f419692545f06787e485f. Construction
//! consumes the tokenizer built from GGUF metadata or the official tokenizer.json.

use ahash::AHashMap;

use tokenizers::{AddedVocabulary, Tokenizer};

use super::{encode_messages_with_context, EncodeOptions, EncodedPrompt, EncodingError, Message};

mod memo;

/// A reusable, owned V4.1 tokenizer. Preparing it once removes ALL added-token
/// matching from ordinary text, including added tokens marked `special=false`.
/// The BPE model, vocabulary IDs, normalizer and pre-tokenizer are unchanged.
/// No shared/global tokenizer is mutated and no tokenizer is rebuilt per request.
#[derive(Clone)]
pub struct V41PromptTokenizer {
    plain: Tokenizer,
    controls: AHashMap<String, u32>,
    memo: Option<memo::SpanMemo>,
}

impl V41PromptTokenizer {
    pub fn new(mut tokenizer: Tokenizer) -> Result<Self, EncodingError> {
        let controls = tokenizer.get_added_vocabulary().get_vocab().clone();
        tokenizer.with_added_vocabulary(AddedVocabulary::new());
        // Padding/truncation are batching policies, not native prompt semantics.
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(tokenizer_error)?;
        Ok(Self {
            plain: tokenizer,
            controls,
            memo: None,
        })
    }

    /// Only for the deterministic, prefix-space-free DeepSeek GGUF tokenizer.
    /// Arbitrary tokenizer.json pipelines must keep their original span boundaries.
    pub(crate) fn for_embedded(tokenizer: Tokenizer) -> Result<Self, EncodingError> {
        let mut prepared = Self::new(tokenizer)?;
        prepared.memo = Some(memo::SpanMemo::default());
        Ok(prepared)
    }

    /// Encode only encoder-produced prompts. Span order, bounds and UTF-8
    /// alignment are guaranteed by the immutable rendering, not a text rescan.
    /// Adjacent controls are independent IDs; BOS/EOS are never added here.
    pub fn encode(&self, prompt: &EncodedPrompt) -> Result<Vec<u32>, EncodingError> {
        let text = prompt.as_str();
        let mut ids = Vec::new();
        let mut cursor = 0;
        for range in prompt.special_ranges() {
            self.append_plain(&text[cursor..range.start], &mut ids)?;
            let spelling = &text[range.clone()];
            ids.push(*self.controls.get(spelling).ok_or_else(|| {
                EncodingError::Tokenization(format!(
                    "explicit V4.1 control {spelling:?} is absent from the added vocabulary"
                ))
            })?);
            cursor = range.end;
        }
        self.append_plain(&text[cursor..], &mut ids)?;
        Ok(ids)
    }

    /// End-to-end native consumer boundary, retaining current image records.
    /// Context affects protocol state only; it contributes no tokens or images.
    pub fn encode_messages(
        &self,
        messages: &[Message],
        context: &[Message],
        options: EncodeOptions,
    ) -> Result<(EncodedPrompt, Vec<u32>), EncodingError> {
        let prompt = encode_messages_with_context(messages, context, options)?;
        let ids = self.encode(&prompt)?;
        Ok((prompt, ids))
    }

    fn append_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), EncodingError> {
        if let Some(memo) = &self.memo {
            return memo.append(&self.plain, text, ids);
        }
        if !text.is_empty() {
            let encoding = self
                .plain
                .encode_fast(text, false)
                .map_err(tokenizer_error)?;
            ids.extend_from_slice(encoding.get_ids());
        }
        Ok(())
    }
}

fn tokenizer_error(error: tokenizers::Error) -> EncodingError {
    EncodingError::Tokenization(error.to_string())
}
