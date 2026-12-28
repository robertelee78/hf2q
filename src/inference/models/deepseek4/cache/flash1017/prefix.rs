//! One Flash-1017 slot. The graph owns the only token ledger.
//! Output can be retokenized by the client, so retain the prompt boundary as
//! well as a recovery point inside or before the assistant header. Neither is a
//! speculative checkpoint or an HTTP admission path.

pub(crate) mod cohort;
mod disk;
pub(crate) mod resume;
mod spill;
#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxBuffer};

use super::storage::cut::{Cut, EXTRA};
use super::{Cache, Progress, Snapshot};
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::flash1017::{Draft, Flash1017, Modifiers, PromptScratch};
use crate::inference::vision::PromptPictures;
use super::storage::points::{opening, OPENING_TOKEN_BYTES, SPACING};
use resume::Conversations;
use crate::serve::{api::engine_deepseek4::RECOVERY_TAIL_TOKENS, gpu::GpuContext};

// At most Assistant + thinking delimiter + action, plus one plain BPE
// boundary. Keep within the shared replay bound, but don't spend eight rows
// on 1017: B6's warm-text case permits a loss of only four prompt tokens.
pub(super) const HEADER_TAIL: usize = 4;
const _: () = assert!(HEADER_TAIL <= RECOVERY_TAIL_TOKENS);

// The served snapshot is armed immediately before the final prompt ID.
// This is a numerical boundary: changing it changes the verification width.
// Keep the diagnostic's conservative allowance for a rewritten task header.
fn recovery_split(served: bool, len: usize, cached: usize) -> usize {
    let tail = if served { 1 } else { HEADER_TAIL };
    len.saturating_sub(tail).max(cached)
}

// When no previous chunk can have prefetched the Engram rows, send a
// span-aligned lead. The rest must still end exactly at the snapshot.
fn next_chunk(served: bool, cursor: usize, boundary: usize, budget: usize) -> usize {
    let rows = budget.min(boundary - cursor);
    if served && cursor == 0 && rows >= 4096 {
        rows / 2 / 256 * 256
    } else {
        rows
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Execution {
    Diagnostic { flash: bool },
    Served,
}

impl Execution {
    pub(crate) fn served_bytes(self, cfg: &super::Deepseek4Config) -> Result<u64> {
        if self != Self::Served {
            return Ok(0);
        }
        let k = u64::from(cfg.hidden_size);
        ensure!(k % 64 == 0, "Head8 requires complete groups of 64");
        u64::from(cfg.vocab_size)
            .checked_mul(k + k / 64 * 4)
            .and_then(|size| size.checked_add(2 * 32 * 4))
            .context("Head8 and period tables overflow")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixSource {
    Cold,
    Live,
    Prompt,
    /// An earlier boundary kept while a side request extended the slot.
    Kept,
    Recovery,
    EncoderCut,
    /// A restore point inside an earlier prompt of this slot.
    Point,
    Disk,
    /// Kept in memory when another conversation took its slot.
    Spilled,
    /// Copied from another conversation with the same opening.
    Shared,
}

pub struct Prefill {
    pub source: PrefixSource,
    /// Actual cache cursor immediately before the first suffix forward.
    pub cached_tokens: usize,
    /// The last projected row predicts the next token.
    pub logits: MlxBuffer,
}

#[derive(Clone)]
struct Key {
    fingerprint: [u8; 32],
    controls: [u8; 3],
    pictures: PromptPictures,
}

impl Key {
    fn new(cache: &Cache, options: &EncodeOptions, pictures: &PromptPictures) -> Self {
        let thinking = match options.thinking_mode {
            ThinkingMode::Chat => 0,
            ThinkingMode::Thinking => 1,
        };
        Self {
            fingerprint: cache.fingerprint,
            pictures: pictures.clone(),
            controls: [
                thinking,
                options.reasoning_effort.budget(),
                u8::from(options.drop_thinking),
            ],
        }
    }

    fn same_model(&self, other: &Self) -> bool {
        (self.fingerprint, self.controls) == (other.fingerprint, other.controls)
    }
}

struct Turn {
    key: Key,
    // A pending append may overwrite the live windows. Only the previous
    // compatible checkpoint is reusable until the entire prompt commits.
    restore_only: bool,
    prompt: Snapshot,
    recovery: Option<Snapshot>,
    // Clients interleave side requests (titles, recaps, predicted input) with
    // the conversation. Those extend this slot past a boundary that the next
    // real turn still shares, so keep the newest ones in position order.
    kept: Vec<Snapshot>,
}

const KEPT: usize = 2;

impl Turn {
    fn suspend(previous: Option<Self>, source: PrefixSource) -> Option<Self> {
        let turn = previous?;
        let mut kept = turn.kept;
        let prompt = match source {
            PrefixSource::Live | PrefixSource::Prompt | PrefixSource::Point => turn.prompt,
            // Resume dropped every later boundary; the last one was restored.
            PrefixSource::Kept => {
                let restored = kept.pop()?;
                if turn.prompt.position < restored.position {
                    Self::keep(&mut kept, turn.prompt);
                }
                restored
            }
            // Restoring the shorter checkpoint invalidated the old prompt.
            PrefixSource::Recovery | PrefixSource::EncoderCut => turn.recovery?,
            PrefixSource::Cold | PrefixSource::Disk | PrefixSource::Spilled | PrefixSource::Shared => return None,
        };
        Some(Self {
            key: turn.key,
            restore_only: true,
            prompt,
            recovery: None,
            kept,
        })
    }

    /// Continue from a restore point. It has no decoder rows, so it is only a
    /// rollback anchor until the next prompt commits.
    fn rewind(cache: &mut Cache, key: Key, mut kept: Vec<Snapshot>, position: usize) -> Result<Self> {
        kept.retain(|k| k.position <= position);
        Ok(Self {
            key,
            restore_only: true,
            prompt: cache.rewind(position)?,
            recovery: None,
            kept,
        })
    }

    fn checkpoint(cache: &mut Cache, prior: &Option<Self>) -> Result<Option<Snapshot>> {
        // On a short retry the rollback point is also the recovery split.
        // Leave it in place until publication rather than copying the windows.
        if cache.position() == 0
            || prior.as_ref().is_some_and(|t| t.prompt.position == cache.position())
        {
            return Ok(None);
        }
        let mut anchor = cache.snapshot()?;
        anchor.cut = cache.storage.cut.take();
        Ok(Some(anchor))
    }

    fn publish(
        prior: &mut Option<Self>,
        cache: &mut Cache,
        key: Key,
        recovery: Option<Snapshot>,
    ) -> Result<()> {
        let (mut kept, prompt) = match prior.take() {
            Some(turn) => (turn.kept, Some(turn.prompt)),
            None => (Vec::new(), None),
        };
        let recovery = match recovery {
            Some(recovery) => {
                if let Some(prompt) = prompt {
                    Self::keep(&mut kept, prompt);
                }
                Some(recovery)
            }
            None => prompt,
        };
        kept.drain(..kept.len().saturating_sub(KEPT));
        *prior = Some(Self {
            key,
            restore_only: false,
            prompt: cache.snapshot()?,
            recovery,
            kept,
        });
        Ok(())
    }

    /// Only complete decoder states can restart an arbitrary short suffix.
    fn keep(kept: &mut Vec<Snapshot>, anchor: Snapshot) {
        if anchor.progress.decoder != anchor.position {
            return;
        }
        let at = kept.partition_point(|k| k.position < anchor.position);
        if kept.get(at).is_none_or(|k| k.position != anchor.position) {
            kept.insert(at, anchor);
        }
    }

    fn probe(&self, cache: &Cache, input: &[u32], key: &Key) -> Option<(PrefixSource, usize)> {
        if !key.same_model(&self.key) {
            return None;
        }
        // An exact retry still needs a forward for logits. A snapshot can
        // rewind a poisoned append; the poisoned live state itself cannot hit.
        let matches = |n: usize| {
            n < input.len()
                && cache.tokens.get(..n).is_some_and(|prefix| input.starts_with(prefix))
                && self.key.pictures.same_before(&key.pictures, n)
        };
        if !self.restore_only && !cache.poisoned && matches(cache.position()) {
            return Some((PrefixSource::Live, cache.position()));
        }
        // Several boundaries can survive. Restore the deepest one: a shorter
        // hit would silently encode everything between them again.
        let prompt = self.prompt.position;
        // A cancelled continuation may leave a suspended, encoder-only
        // rollback point. It must never be selected for a short suffix.
        let prompt = (matches(prompt)
            && (self.prompt.progress.decoder == prompt || Cut::can_replay(prompt, input.len())))
        .then_some((PrefixSource::Prompt, prompt));
        let kept = self.kept.iter().rev().map(|k| k.position).find(|&n| matches(n));
        let anchor = self.recovery.as_ref();
        let recovery = anchor.map(|a| a.position).filter(|&n| matches(n));
        let cut = || {
            let end = anchor.filter(|_| self.key.pictures.is_empty() && key.pictures.is_empty())?.cut.as_ref()?.end;
            (end - EXTRA..end)
                .rev()
                .find(|&pos| Cut::can_replay(pos, input.len()) && matches(pos))
        };
        // The last of equal positions wins, so list the cheapest restore last.
        [
            recovery.is_none().then(cut).flatten().map(|n| (PrefixSource::EncoderCut, n)),
            recovery.map(|n| (PrefixSource::Recovery, n)),
            kept.map(|n| (PrefixSource::Kept, n)),
            prompt,
        ]
        .into_iter()
        .flatten()
        .max_by_key(|&(_, position)| position)
    }

    fn resume(&mut self, cache: &mut Cache, input: &[u32], key: &Key) -> Result<Option<PrefixSource>> {
        let Some((source, position)) = self.probe(cache, input, key) else {
            return Ok(None);
        };
        match source {
            PrefixSource::Live => {
                cache.restore_history()?;
                // This suffix may be a side request. Keep the reply's end,
                // which the next real turn extends instead.
                if position > self.prompt.position {
                    Self::keep(&mut self.kept, cache.snapshot()?);
                }
            }
            PrefixSource::Prompt => cache.restore(&self.prompt)?,
            PrefixSource::Kept => {
                self.kept.retain(|k| k.position <= position);
                cache.restore(self.kept.last().context("missing kept anchor")?)?;
            }
            PrefixSource::Recovery | PrefixSource::EncoderCut => {
                let anchor = self.recovery.as_mut().context("missing recovery anchor")?;
                if source == PrefixSource::EncoderCut {
                    // Replace the former P-1 rollback point before any suffix
                    // append can overwrite its shared compressed/index rows.
                    let cut = anchor.cut.take().context("missing encoder cut")?;
                    cut.rewind(anchor, cache.plan(), position)?;
                }
                cache.restore(anchor)?;
            }
            PrefixSource::Point | PrefixSource::Cold | PrefixSource::Disk | PrefixSource::Spilled
            | PrefixSource::Shared => unreachable!(),
        }
        // Anything past the restored cursor is about to be overwritten.
        self.kept.retain(|k| k.position <= position);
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
        self.points.clear();
        self.storage.captures.clear();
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
    kept: Conversations,
}

impl PrefixSession {
    pub(crate) fn enable_persistence(&mut self, root: &Path, budget: u64) -> Result<()> {
        self.kept.store = Some(disk::Store::open(root, budget)?);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn save_prompt(&mut self) -> Result<()> {
        if let (Some(store), Some(turn)) = (&mut self.kept.store, &self.kept.slots[0].turn) {
            let schedule = disk::Schedule::Serial { rows: self.max_rows };
            store.save(self.model.cache(), turn, schedule)?;
        }
        Ok(())
    }

    /// Host bytes for conversations whose slot another one takes. A Mac
    /// without room for all restore points keeps less.
    pub(crate) fn spill_budget(&mut self, bytes: u64) {
        self.kept.spill.limit = if self.kept.roomy { bytes } else { bytes.min(spill::TIGHT) };
    }

    /// Without room for all points: the first and the last ones of a prompt.
    /// Spilled conversations keep the openings.
    pub(crate) fn keep_few_points(&mut self, bytes: usize) -> Result<()> {
        let each = bytes / self.slot_count();
        for slot in 0..self.slot_count() {
            let cache = self.model.cache_at(slot)?;
            let points = each / cache.plan().point_bytes().max(1);
            cache.keep_points(each, points * 3 / 5 * SPACING);
        }
        Ok(())
    }

    /// Allow `bytes` for restore points and openings.
    pub(crate) fn keep_points(&mut self, bytes: usize) -> Result<()> {
        self.kept.roomy = true;
        let count = self.slot_count();
        // A new opening is copied before the one it replaces is dropped.
        let openings = (resume::OPENINGS + 1) * opening(count) * OPENING_TOKEN_BYTES;
        let each = bytes.saturating_sub(openings) / count;
        for slot in 0..count {
            self.model.cache_at(slot)?.keep_points(each, opening(count));
        }
        Ok(())
    }

    pub(crate) fn reserve_slots(&mut self, count: usize) -> Result<()> {
        self.model.provision_slots(count)
    }

    pub(crate) fn bind_wide_solo(&mut self) -> Result<()> {
        self.max_rows = self.model.bind_wide_solo()?;
        Ok(())
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.model.slot_count()
    }

    /// Bind the actual retained members, including the complete shard that
    /// owns the excluded Engram tensor, before handing them to the graph.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gguf: GgufFile,
        ctx: GpuContext,
        context: usize,
        max_rows: usize,
        execution: Execution,
        modifiers: Modifiers,
        draft: Option<(&GgufFile, &str)>,
    ) -> Result<(Self, Option<Draft>)> {
        let members = disk::Members::new(&gguf)?;
        let mut identity = disk::identity(&gguf, execution)?;
        identity.glp_sha256 = modifiers.glp.as_ref().map(|e| *e.cache_identity());
        identity.stored_dense = modifiers.stored_dense;
        identity.graft_sha256 = modifiers.graft.as_ref().map(|bank| bank.digest());
        let (model, draft) = if let Some((companion, digest)) = draft {
            let mut artifact_sha256 = [0; 32];
            hex::decode_to_slice(digest, &mut artifact_sha256)?;
            identity.draft = super::identity::DraftPolicy::Dspark {
                artifact_sha256,
                exact_rows: execution != Execution::Served,
                adaptive: execution == Execution::Served,
                depth: 5,
            };
            let (model, draft) =
                Flash1017::load_dspark(gguf, companion, ctx, identity, context, max_rows, modifiers)?;
            (model, Some(draft))
        } else {
            (Flash1017::load(gguf, ctx, identity, context, max_rows, modifiers)?, None)
        };
        members.ensure_unchanged(&identity)?;
        Ok((
            Self {
                model,
                max_rows,
                kept: Conversations::new(),
            },
            draft,
        ))
    }

    #[cfg(test)]
    pub(crate) fn decode_model(&mut self) -> Result<&mut Flash1017> {
        ensure!(
            self.kept.slots[0].turn.as_ref().is_some_and(|turn| !turn.restore_only),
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
        self.prefill_with(input, options, disk, &Default::default(), |model, chunk, remaining, scratch| {
            model.prompt_chunk(chunk, &[], remaining, None, scratch)
        })
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.kept.forget();
        self.model.cache().reset_text_slot()
    }

    /// Let the serving worker supervise and cancel each bounded GPU transaction.
    pub(crate) fn prefill_with<'a>(
        &mut self,
        input: &'a [u32],
        options: &EncodeOptions,
        disk: Option<&Path>,
        pictures: &PromptPictures,
        mut forward: impl FnMut(
            &mut Flash1017,
            &[u32],
            usize,
            &mut PromptScratch<'a>,
        ) -> Result<Option<MlxBuffer>>,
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
        let key = Key::new(cache, options, pictures);
        // Never publish partial prefill, including a stale CED decoder.
        let schedule = disk::Schedule::Serial { rows: self.max_rows };
        let source = self.kept.resume(&mut self.model, 0, input, &key, schedule, disk)?;
        let cache = self.model.cache();
        let cached_tokens = cache.position();
        let served = cache.identity.replay == super::identity::ReplayPolicy::CedLastWindow;
        let split = recovery_split(served, input.len(), cached_tokens);
        let mut cursor = cached_tokens;
        let mut scratch = PromptScratch::default();
        while cursor < split {
            let end = cursor + next_chunk(served, cursor, split, self.max_rows);
            scratch.scheduled_rows = end - cursor;
            if served && pictures.is_empty() && end < split {
                let next = next_chunk(served, end, split, self.max_rows);
                scratch.next = &input[end..end + next];
            }
            forward(&mut self.model, &input[cursor..end], split - end, &mut scratch)?;
            cursor = end;
        }
        let recovery = Turn::checkpoint(self.model.cache(), &self.kept.slots[0].turn)?;
        let mut tail = input[split..].chunks(self.max_rows);
        let last = tail
            .next_back()
            .context("missing Flash-1017 prompt suffix")?;
        for chunk in tail {
            let remaining = input.len() - self.model.cache().position() - chunk.len();
            forward(&mut self.model, chunk, remaining, &mut scratch)?;
        }
        let logits = forward(&mut self.model, last, 0, &mut scratch)?
            .context("missing V4.1 final prompt row")?;
        Turn::publish(&mut self.kept.slots[0].turn, self.model.cache(), key, recovery)?;
        Ok(Prefill {
            source,
            cached_tokens,
            logits,
        })
    }

    /// Advance only with a committed output token. G3 publishes its ledger
    /// after the GPU completes, never on a rejected or failed write.
    #[cfg(test)]
    pub(crate) fn commit_token(
        &mut self,
        token: u32,
        scratch: &mut PromptScratch<'static>,
    ) -> Result<MlxBuffer> {
        self.decode_model()?.forward_vision(&[token], &[], scratch)
    }

    /// Atomically replace this conversation's checkpoint in a private cache
    /// directory. Persist the *prompt*, not mutable or re-tokenized output.
    pub fn persist(&mut self, path: &Path) -> Result<()> {
        let turn = self
            .kept.slots[0]
            .turn
            .as_ref()
            .filter(|turn| !turn.restore_only)
            .context("no committed Flash-1017 prompt")?;
        let schedule = disk::Schedule::Serial { rows: self.max_rows };
        disk::persist(self.model.cache(), path, turn, schedule, 0)
    }
}
