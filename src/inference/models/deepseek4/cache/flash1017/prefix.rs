//! One exact Flash-1017 slot. The graph owns the only token ledger.
//! Output can be retokenized by the client, so retain the prompt boundary as
//! well as a point just before the mutable assistant header. Neither is a
//! speculative checkpoint or an HTTP admission path.

pub(crate) mod cohort;
mod disk;
#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxBuffer};

use super::{Cache, Progress, Snapshot};
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::flash1017::{Draft, Flash1017};
use crate::serve::{api::engine_deepseek4::RECOVERY_TAIL_TOKENS, gpu::GpuContext};

// At most Assistant + thinking delimiter + action, plus one plain BPE
// boundary. Keep within the shared replay bound, but don't spend eight rows
// on 1017: B6's warm-text case permits a loss of only four prompt tokens.
const HEADER_TAIL: usize = 4;
const _: () = assert!(HEADER_TAIL <= RECOVERY_TAIL_TOKENS);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixSource {
    Cold,
    Live,
    Prompt,
    Recovery,
    Disk,
}

pub struct Prefill {
    pub source: PrefixSource,
    /// Actual cache cursor immediately before the first suffix forward.
    pub cached_tokens: usize,
    /// The final suffix chunk; its last row predicts the next token.
    pub logits: MlxBuffer,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    fingerprint: [u8; 32],
    controls: [u8; 3],
    vision: Option<[u8; 32]>,
}

impl Key {
    fn new(cache: &Cache, options: &EncodeOptions) -> Self {
        let thinking = match options.thinking_mode {
            ThinkingMode::Chat => 0,
            ThinkingMode::Thinking => 1,
        };
        Self {
            fingerprint: cache.fingerprint,
            vision: None,
            controls: [
                thinking,
                options.reasoning_effort.budget(),
                u8::from(options.drop_thinking),
            ],
        }
    }
}

struct Turn {
    key: Key,
    prompt: Snapshot,
    recovery: Option<Snapshot>,
}

impl Turn {
    fn probe(&self, cache: &Cache, input: &[u32], key: Key) -> Option<(PrefixSource, Option<&Snapshot>)> {
        if key != self.key {
            return None;
        }
        // An exact retry still needs a forward for logits. A snapshot can
        // rewind a poisoned append; the poisoned live state itself cannot hit.
        let matches = |n: usize| {
            n < input.len() && cache.tokens.get(..n).is_some_and(|prefix| input.starts_with(prefix))
        };
        if !cache.poisoned && matches(cache.position()) {
            return Some((PrefixSource::Live, None));
        }
        if matches(self.prompt.position) {
            Some((PrefixSource::Prompt, Some(&self.prompt)))
        } else {
            self.recovery
                .as_ref()
                .filter(|anchor| matches(anchor.position))
                .map(|anchor| (PrefixSource::Recovery, Some(anchor)))
        }
    }

    fn resume(&self, cache: &mut Cache, input: &[u32], key: Key) -> Result<Option<PrefixSource>> {
        let Some((source, anchor)) = self.probe(cache, input, key) else {
            return Ok(None);
        };
        if let Some(anchor) = anchor {
            cache.restore(anchor)?;
        } else {
            cache.restore_history()?;
        }
        Ok(Some(source))
    }
}

impl Cache {
    fn reset_text_slot(&mut self) -> Result<()> {
        if self.position() == 0 && !self.poisoned {
            return Ok(());
        }
        // Match a fresh allocation, including pending ratio-two pools and
        // unpublished ring bytes. Append-only sections are hidden at zero.
        self.poisoned = true;
        self.anchors.clear();
        self.storage.sections_mut(0, false, |_, bytes| {
            bytes.fill(0);
            Ok(())
        })?;
        self.tokens.clear();
        self.images.clear();
        self.progress = Progress {
            decoder: 0,
            draft: 0,
        };
        self.restore_history()?;
        self.poisoned = false;
        Ok(())
    }
}

pub struct PrefixSession {
    model: Flash1017,
    max_rows: usize,
    turn: Option<Turn>,
}

impl PrefixSession {
    pub(crate) fn reserve_slots(&mut self, count: usize) -> Result<()> {
        self.model.provision_slots(count)
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.model.slot_count()
    }

    /// Bind the actual retained members, including the complete shard that
    /// owns the excluded Engram tensor, before handing them to the graph.
    pub fn load(
        gguf: GgufFile,
        ctx: GpuContext,
        context: usize,
        max_rows: usize,
        flash_attention: bool,
    ) -> Result<Self> {
        let identity = disk::identity(&gguf, flash_attention)?;
        let model = Flash1017::load(gguf, ctx, identity, context, max_rows)?;
        Ok(Self {
            model,
            max_rows,
            turn: None,
        })
    }

    pub(crate) fn load_dspark(
        gguf: GgufFile,
        companion: &GgufFile,
        ctx: GpuContext,
        context: usize,
        max_rows: usize,
        text_digest: &str,
        draft_digest: &str,
    ) -> Result<(Self, Draft)> {
        let mut identity = disk::identity(&gguf, true)?;
        ensure!(
            hex::encode(identity.model_sha256) == text_digest,
            "DSpark target identity mismatch"
        );
        let mut artifact_sha256 = [0; 32];
        hex::decode_to_slice(draft_digest, &mut artifact_sha256)?;
        identity.draft = super::identity::DraftPolicy::Dspark {
            artifact_sha256,
            exact_rows: true,
            adaptive: false,
            depth: 5,
        };
        let (model, draft) =
            Flash1017::load_dspark(gguf, companion, ctx, identity, context, max_rows)?;
        Ok((
            Self {
                model,
                max_rows,
                turn: None,
            },
            draft,
        ))
    }

    pub(crate) fn decode_model(&mut self) -> Result<&mut Flash1017> {
        ensure!(
            self.turn.is_some(),
            "Flash-1017 decode without a committed prompt"
        );
        Ok(&mut self.model)
    }

    /// Supply E1's complete rendered text IDs and the options used to encode
    /// them. An optional private on-disk prompt checkpoint is a cold-start
    /// candidate, never authority to override a change of controls in a slot.
    pub fn prefill(
        &mut self,
        input: &[u32],
        options: &EncodeOptions,
        disk: Option<&Path>,
    ) -> Result<Prefill> {
        self.prefill_with(input, options, disk, None, Flash1017::forward)
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.turn = None;
        self.model.cache().reset_text_slot()
    }

    /// Let the serving worker supervise and cancel each bounded GPU transaction.
    pub(crate) fn prefill_with(
        &mut self,
        input: &[u32],
        options: &EncodeOptions,
        disk: Option<&Path>,
        vision: Option<[u8; 32]>,
        mut forward: impl FnMut(&mut Flash1017, &[u32]) -> Result<MlxBuffer>,
    ) -> Result<Prefill> {
        let cache = self.model.cache();
        ensure!(
            !input.is_empty() && input.len() <= cache.plan().context(),
            "invalid Flash-1017 prompt length"
        );
        ensure!(
            input.iter().all(|&id| id < cache.config.vocab_size),
            "invalid Flash-1017 prompt ID"
        );
        let key = Key { vision, ..Key::new(cache, options) };
        // Revoke the old turn before mutating its slot. Partial prefill, even
        // if one or more chunks succeeded, never becomes a reusable prefix.
        let previous = self.turn.take();
        let disk_allowed = previous.as_ref().is_none_or(|turn| turn.key == key);
        let memory = match previous {
            Some(turn) => turn.resume(cache, input, key)?,
            None => None,
        };
        let source = match (memory, disk) {
            (None, Some(path)) if disk_allowed => disk::resume(cache, path, input, key)?,
            _ => memory,
        };
        let source = match source {
            Some(hit) => hit,
            None => {
                cache.reset_text_slot()?;
                PrefixSource::Cold
            }
        };
        let cached_tokens = cache.position();
        let split = input.len().saturating_sub(HEADER_TAIL).max(cached_tokens);
        for chunk in input[cached_tokens..split].chunks(self.max_rows) {
            forward(&mut self.model, chunk)?;
        }
        let recovery = if split > 0 {
            Some(self.model.cache().snapshot()?)
        } else {
            None
        };
        let mut tail = input[split..].chunks(self.max_rows);
        let last = tail
            .next_back()
            .context("missing Flash-1017 prompt suffix")?;
        for chunk in tail {
            forward(&mut self.model, chunk)?;
        }
        let logits = forward(&mut self.model, last)?;
        let prompt = self.model.cache().snapshot()?;
        self.turn = Some(Turn {
            key,
            prompt,
            recovery,
        });
        Ok(Prefill {
            source,
            cached_tokens,
            logits,
        })
    }

    /// Advance only with a committed output token. G3 publishes its ledger
    /// after the GPU completes, never on a rejected or failed write.
    pub fn commit_token(&mut self, token: u32) -> Result<MlxBuffer> {
        self.decode_model()?.forward(&[token])
    }

    /// Atomically replace this conversation's checkpoint in a private cache
    /// directory. Persist the *prompt*, not mutable or re-tokenized output.
    pub fn persist(&mut self, path: &Path) -> Result<()> {
        let turn = self
            .turn
            .as_ref()
            .context("no committed Flash-1017 prompt")?;
        disk::persist(self.model.cache(), path, turn)
    }
}
