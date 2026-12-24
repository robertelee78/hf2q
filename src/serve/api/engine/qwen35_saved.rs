//! `--kv-persist` for the Qwen SlotAware worker: what a slot is saved as, and
//! when. The files are `kv_persist::conversations`.
//!
//! A saved conversation is a spill (`qwen35_slot_spill`) on disk. Its rows go
//! out after each turn, a chunk between two steps of the worker. The state
//! that is not rows is large and replaces itself, so it is written only when
//! the conversation has been quiet for [`QUIET`], after an answer if the last
//! time was [`BUSY`] ago, when its slot is given to another one, and when the
//! server stops. A server that is killed loses what came after the last time,
//! or the whole saved conversation if it had gone back to an earlier message
//! since. A request that continues a saved
//! conversation gets it as a spill and resumes as from any other.

use super::qwen35_slot_spill::Qwen35SlotSpill;
use super::{qwen35_state_fits, Qwen35RetainedPrefix, SlotId};
use crate::inference::models::qwen35::kv_cache::HybridKvCache;
use crate::inference::spec_decode::dflash2::runtime::DFlash2Runtime;
use crate::inference::vision::PromptPictures;
use crate::serve::api::engine_qwen35::{
    anchor_store::{DraftRestore, Qwen35Anchor, Qwen35AnchorStore},
    decode_route_evidence::DFlash2Refusal,
    steering_and_graft_params_hash, Qwen35DraftPrefix, Qwen35LoadedModel, Qwen35SpecPrefixBoundary,
};
use crate::serve::kv_persist::conversations::{
    Bytes, Conversations, Cut, Hash, Job, Ledger, Stopped,
};
use crate::serve::kv_persist::families::qwen35_disk_persistor::{
    Qwen35DiskPersistor, QWEN35_ROPE_CONVENTION,
};
use anyhow::{ensure, Context, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const QUIET: Duration = Duration::from_secs(2);
/// A conversation that is never quiet is saved after an answer this often.
const BUSY: Duration = Duration::from_secs(600);
/// Rows copied at once, so that other conversations hardly wait.
const CHUNK: usize = 1024;
/// Rows stay in their slot while this much waits for the disk.
const WAITING: u64 = 1 << 30;
/// A slot that is given up while this much waits is not saved further.
const LIMIT: u64 = 4 << 30;
/// Reading a state costs as much as computing a few hundred rows.
const WORTH: usize = 512;

/// The rows of a slot that are on their way to the disk.
#[derive(Default)]
pub(in crate::serve::api) struct SavedRows {
    /// 0 before the first.
    id: u64,
    tokens: Vec<u32>,
    pictures: PromptPictures,
    /// The first row after each chunk.
    chunks: Vec<usize>,
    ended: bool,
    since: Option<Instant>,
    /// The last time all of it was saved, or its start.
    written: Option<Instant>,
}

/// A copy goes on as another conversation, so it does not share the files.
impl Clone for SavedRows {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl SavedRows {
    pub(super) fn id(&self) -> u64 {
        self.id
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    fn overdue(&self) -> bool {
        self.written
            .is_some_and(|written| written.elapsed() > BUSY)
    }

    fn rows(&self) -> usize {
        self.chunks.last().copied().unwrap_or(0)
    }
}

/// What a cut has beside its image.
#[derive(Deserialize, Serialize)]
struct State {
    prediction_rows: Option<u32>,
    logits: usize,
    /// Tokens and shape of the target's last hidden row.
    hidden: Option<(usize, Vec<usize>)>,
    drafter_bytes: usize,
}

#[derive(Deserialize, Serialize)]
struct Body {
    prediction_rows: Option<u32>,
    prediction_bytes: usize,
    /// One for each cut of the ledger; the last is where the slot stood.
    states: Vec<State>,
}

struct Shared(MlxBuffer);

impl AsRef<[u8]> for Shared {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice().unwrap_or_default()
    }
}

fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, rest) = bytes
        .split_at_checked(n)
        .context("the saved state is incomplete")?;
    *bytes = rest;
    Ok(head)
}

/// What the worker should do before it waits for a request.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Save {
    Done,
    /// Something is left, but not for now.
    Later,
    More,
}

pub(in crate::serve::api) struct Qwen35Saver {
    files: Conversations,
    /// Weights, steering and cache layout.
    key: Hash,
}

impl Qwen35Saver {
    pub(super) fn open(
        store: &Qwen35DiskPersistor,
        model: &Qwen35LoadedModel,
        kv: &HybridKvCache,
    ) -> Result<Self> {
        let (root, weights, budget) = store.settings();
        ensure!(model.model.kv_graft.is_none(), "not with a K/V graft");
        let mut key = Sha256::new();
        key.update(weights);
        key.update(steering_and_graft_params_hash(model.model.glp.as_ref(), None).to_le_bytes());
        key.update(QWEN35_ROPE_CONVENTION);
        key.update(kv.slot_layout()?);
        let files = Conversations::open(root, "qwen3", budget)?;
        // The serial engine's own, if it never saved there.
        let _ = std::fs::remove_dir(root.join(hex::encode(&weights[..16])));
        Ok(Self {
            files,
            key: key.finalize().into(),
        })
    }

    /// Save a little of one idle slot. The slot must have no work.
    pub(super) fn step(
        &self,
        kv: &mut HybridKvCache,
        slot: SlotId,
        retained: &mut Qwen35RetainedPrefix,
        anchors: &Qwen35AnchorStore,
        draft: DraftRestore<'_>,
        now: bool,
    ) -> Result<Save> {
        let result = self.try_step(kv, slot, retained, anchors, draft, now);
        // Once is enough for the same state.
        retained.saved.ended |= result.is_err();
        result
    }

    fn try_step(
        &self,
        kv: &mut HybridKvCache,
        slot: SlotId,
        retained: &mut Qwen35RetainedPrefix,
        anchors: &Qwen35AnchorStore,
        draft: DraftRestore<'_>,
        now: bool,
    ) -> Result<Save> {
        // Nothing can be taken up again without an anchor beside it.
        if retained.tokens.is_empty() || anchors.committed().is_empty() {
            return Ok(Save::Done);
        }
        self.follow(retained);
        let saved = &mut retained.saved;
        if saved.ended || self.files.stopped(saved.id).is_some() {
            return Ok(Save::Done);
        }
        if !now && self.full() {
            return Ok(Save::Later);
        }
        let total = saved.tokens.len();
        ensure!(
            kv.sequence_len_for_slot(slot)? as usize == total,
            "the slot moved on"
        );
        let overdue = saved.overdue();
        if saved.rows() < total {
            let rows = saved.rows()..total.min(saved.rows() + CHUNK);
            let bytes = kv.copy_slot_rows(slot, rows.clone())?;
            let rows_left = rows.end < total;
            let keep = saved.chunks.len();
            saved.chunks.push(rows.end);
            self.files.save(Job {
                id: saved.id,
                keep,
                rows: vec![(rows, bytes)],
                end: None,
            });
            if !overdue || rows_left {
                return Ok(Save::More);
            }
        }
        let quiet = now || overdue;
        if !quiet && saved.since.is_some_and(|since| since.elapsed() < QUIET) {
            return Ok(Save::Later);
        }
        let end = self.end(kv, slot, retained, anchors, draft)?;
        let saved = &mut retained.saved;
        let keep = saved.chunks.len();
        self.files.save(Job {
            id: saved.id,
            keep,
            rows: Vec::new(),
            end: Some(end),
        });
        saved.ended = true;
        saved.written = Some(Instant::now());
        Ok(Save::Done)
    }

    /// Whether a slot that goes on at once should be saved before that.
    pub(super) fn overdue(&self, retained: &mut Qwen35RetainedPrefix) -> bool {
        self.follow(retained);
        retained.saved.overdue()
    }

    /// Whether so much waits for the disk that memory would run short.
    pub(super) fn full(&self) -> bool {
        self.files.waiting() > WAITING
    }

    /// Save what is left of a slot now. It never waits for the disk: other
    /// conversations are waiting for the worker.
    pub(super) fn finish(
        &self,
        kv: &mut HybridKvCache,
        slot: SlotId,
        retained: &mut Qwen35RetainedPrefix,
        anchors: &Qwen35AnchorStore,
        mut draft: DraftRestore<'_>,
    ) -> Result<()> {
        loop {
            ensure!(self.files.waiting() < LIMIT, "the disk is too slow for it");
            let draft = draft
                .as_mut()
                .map(|(device, runtime)| (*device, &mut **runtime));
            if self.step(kv, slot, retained, anchors, draft, true)? == Save::Done {
                return Ok(());
            }
        }
    }

    /// Let `retained.saved` stand for the tokens the slot holds now.
    fn follow(&self, retained: &mut Qwen35RetainedPrefix) {
        let saved = &mut retained.saved;
        if saved.tokens == retained.tokens && saved.pictures == retained.pictures {
            return;
        }
        if saved.id == 0 || self.files.stopped(saved.id) == Some(Stopped::Gone) {
            let id = rand::random::<u64>().max(1);
            *saved = SavedRows {
                id,
                ..SavedRows::default()
            };
        }
        let same = saved
            .tokens
            .iter()
            .zip(&retained.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let pictures = &retained.pictures;
        saved
            .chunks
            .retain(|&end| end <= same && saved.pictures.same_before(pictures, end));
        saved.tokens.clone_from(&retained.tokens);
        saved.pictures = retained.pictures.clone();
        saved.ended = false;
        saved.since = Some(Instant::now());
        saved.written = saved.written.or(saved.since);
    }

    fn end(
        &self,
        kv: &mut HybridKvCache,
        slot: SlotId,
        retained: &Qwen35RetainedPrefix,
        anchors: &Qwen35AnchorStore,
        draft: DraftRestore<'_>,
    ) -> Result<(Ledger, Vec<Bytes>)> {
        let tokens = &retained.tokens;
        let live = kv.snapshot_slot_anchor(slot, tokens.len())?;
        let live_draft = match draft {
            Some((device, runtime)) if retained.draft_prefix.maintained() => Some(Arc::new(
                runtime.snapshot_lane_checkpoint(device, slot.0 as usize)?,
            )),
            _ => None,
        };
        let prediction = kv.copy_slot_mtp(slot)?;
        let mut cuts = Vec::new();
        let mut states = Vec::new();
        let mut parts: Vec<Bytes> = Vec::new();
        let committed = anchors.committed().iter().map(|anchor| {
            let len = anchor.prompt_tokens.len();
            (
                len,
                &anchor.kv,
                &anchor.prefill_logits[..],
                &anchor.spec,
                &anchor.draft,
            )
        });
        let last = (tokens.len(), &live, &[][..], &retained.spec, &live_draft);
        for (len, state, logits, spec, draft) in committed.chain([last]) {
            let (image, prediction_rows) = state.saved_parts()?;
            parts.push(Box::new(Shared(image)));
            parts.push(Box::new(bytemuck::cast_slice::<f32, u8>(logits).to_vec()));
            let spec = spec
                .as_ref()
                .filter(|s| s.pending_target_hidden.dtype() == DType::F32);
            if let Some(spec) = spec {
                parts.push(Box::new(Shared(spec.pending_target_hidden.clone())));
            }
            let mut drafter_bytes = 0;
            let drafter = draft.as_ref().map(|draft| {
                let (rings, drafter) = draft.saved_parts();
                drafter_bytes = rings.data_byte_len();
                parts.push(Box::new(Shared(rings)));
                drafter
            });
            let hidden = spec.map(|s| (s.token_count, s.pending_target_hidden.shape().to_vec()));
            states.push(State {
                prediction_rows,
                logits: logits.len(),
                hidden,
                drafter_bytes,
            });
            cuts.push(Cut {
                tokens: len,
                drafter,
            });
        }
        let (prediction_rows, prediction) = prediction.unzip();
        let prediction = prediction.unwrap_or_default();
        let body = Body {
            prediction_rows,
            prediction_bytes: prediction.len(),
            states,
        };
        let body = serde_json::to_vec(&body)?;
        let mut start = (body.len() as u64).to_le_bytes().to_vec();
        start.extend(body);
        start.extend(prediction);
        parts.insert(0, Box::new(start));
        let ledger = Ledger {
            key: self.key,
            tokens: tokens.clone(),
            pictures: retained.pictures.before(tokens.len()).to_vec(),
            cuts,
        };
        Ok((ledger, parts))
    }

    #[allow(clippy::too_many_arguments)]
    /// A saved conversation that has more of this prompt than `cached`
    /// tokens, as a spill. `held` are the conversations in memory.
    pub(super) fn load(
        &self,
        kv: &HybridKvCache,
        prompt: &[u32],
        pictures: &PromptPictures,
        cached: usize,
        require_paired: bool,
        held: &[u64],
        empty: &Qwen35AnchorStore,
        device: &MlxDevice,
        runtime: Option<&DFlash2Runtime>,
    ) -> Option<Qwen35SlotSpill> {
        let drafter = runtime.and_then(|runtime| runtime.checkpoint_identity().ok());
        let score = |ledger: &Ledger| {
            let held = PromptPictures::new(ledger.pictures.iter().copied());
            let usable = |cut: &&Cut| {
                ledger
                    .tokens
                    .get(..cut.tokens)
                    .is_some_and(|tokens| prompt.starts_with(tokens))
                    && qwen35_state_fits(&held.until(cut.tokens), cut.tokens, pictures)
                    && (!require_paired || cut.drafter.is_some() && cut.drafter == drafter)
            };
            // Where the slot stood there are no scores to go on from.
            let (live, anchors) = ledger.cuts.split_last()?;
            let live = Some(live).filter(|live| live.tokens < prompt.len());
            let longest = anchors
                .iter()
                .chain(live)
                .filter(usable)
                .map(|cut| cut.tokens)
                .max()?;
            let fits = ledger.key == self.key && ledger.tokens.len() <= kv.max_seq_len as usize;
            (fits && longest >= cached + WORTH).then_some(longest)
        };
        // A damaged one is removed, so the next best has its turn.
        for _ in 0..4 {
            let (id, tokens) = self.files.find(score)?;
            let started = Instant::now();
            let shared = held.contains(&id) || self.files.queued(id);
            match self.read(kv, id, empty, device, runtime, drafter) {
                Ok(mut spill) => {
                    tracing::info!(
                        tokens,
                        ms = started.elapsed().as_millis() as u64,
                        "conversation read from disk"
                    );
                    // Two that go on from here must not write the same files.
                    if shared {
                        spill.retained.saved = SavedRows::default();
                    }
                    return Some(spill);
                }
                Err(error) => {
                    tracing::warn!(
                        "a saved conversation cannot be used: {error:#}; it is computed again"
                    )
                }
            }
        }
        None
    }

    fn read(
        &self,
        kv: &HybridKvCache,
        id: u64,
        empty: &Qwen35AnchorStore,
        device: &MlxDevice,
        runtime: Option<&DFlash2Runtime>,
        drafter: Option<Hash>,
    ) -> Result<Qwen35SlotSpill> {
        let start = |ledger: &Ledger, body: &[u8]| {
            let spill = Self::state(kv, ledger, body, empty, device, runtime, drafter)?;
            Ok((spill, Vec::new()))
        };
        let (mut spill, chunks) = self.files.load(id, start, |(spill, chunks), rows, bytes| {
            chunks.push(rows.end);
            kv.place_slot_rows(&mut spill.kv, rows, bytes)
        })?;
        let (tokens, pictures) = (
            spill.retained.tokens.clone(),
            spill.retained.pictures.clone(),
        );
        ensure!(
            chunks.last() == Some(&tokens.len()),
            "its rows are not complete"
        );
        spill.retained.saved = SavedRows {
            id,
            tokens,
            pictures,
            chunks,
            ended: true,
            since: None,
            written: None,
        };
        Ok(spill)
    }

    /// The spill without its rows.
    fn state(
        kv: &HybridKvCache,
        ledger: &Ledger,
        body: &[u8],
        empty: &Qwen35AnchorStore,
        device: &MlxDevice,
        runtime: Option<&DFlash2Runtime>,
        drafter: Option<Hash>,
    ) -> Result<Qwen35SlotSpill> {
        let tokens = ledger.tokens.clone();
        let total = u32::try_from(tokens.len())?;
        let mut rest = body;
        let len = u64::from_le_bytes(take(&mut rest, 8)?.try_into()?);
        let parts: Body = serde_json::from_slice(take(&mut rest, usize::try_from(len)?)?)?;
        let prediction = take(&mut rest, parts.prediction_bytes)?;
        let mut spill =
            kv.blank_slot_spill(total, parts.prediction_rows.map(|n| (n, prediction)))?;
        let pictures = PromptPictures::new(ledger.pictures.iter().copied());
        ensure!(
            parts.states.len() == ledger.cuts.len(),
            "its states are not complete"
        );
        let mut states = Vec::new();
        for (cut, state) in ledger.cuts.iter().zip(parts.states) {
            let tokens = tokens
                .get(..cut.tokens)
                .context("its states are not complete")?;
            let image = take(&mut rest, kv.slot_anchor_image_bytes()?)?;
            let anchor =
                kv.saved_slot_anchor(&spill, cut.tokens as u32, state.prediction_rows, image)?;
            let logits = take(&mut rest, state.logits * 4)?.chunks_exact(4);
            let logits = logits
                .map(|x| f32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
                .collect();
            let spec = match state.hidden {
                Some((token_count, shape)) => {
                    let bytes = take(&mut rest, shape.iter().product::<usize>() * 4)?;
                    let mut hidden = device.alloc_buffer(bytes.len(), DType::F32, shape)?;
                    hidden.as_mut_slice::<u8>()?.copy_from_slice(bytes);
                    Some(Qwen35SpecPrefixBoundary {
                        token_count,
                        pending_target_hidden: hidden,
                    })
                }
                None => None,
            };
            let rings = take(&mut rest, state.drafter_bytes)?;
            let draft = match runtime {
                Some(runtime) if cut.drafter.is_some() && cut.drafter == drafter => Some(Arc::new(
                    runtime.saved_lane_checkpoint(device, tokens, rings)?,
                )),
                _ => None,
            };
            let draft_prefix = match &draft {
                Some(_) => Qwen35DraftPrefix::Maintained,
                None if pictures.is_empty() => Qwen35DraftPrefix::default(),
                None => Qwen35DraftPrefix::TargetOnly(DFlash2Refusal::Vision),
            };
            states.push(Qwen35Anchor {
                id: 0,
                request: 0,
                prompt_tokens: tokens.to_vec(),
                kv: anchor,
                prefill_logits: logits,
                pictures: pictures.until(cut.tokens),
                spec,
                draft,
                discard_only: false,
                draft_prefix,
            });
        }
        ensure!(rest.is_empty(), "its states do not fit this model");
        let live = states
            .pop()
            .filter(|live| live.prompt_tokens.len() == tokens.len());
        let live = live.context("its states are not complete")?;
        kv.place_slot_state(&mut spill, &live.kv)?;
        let mut anchors = empty.empty_like();
        for (request, anchor) in (1..).zip(states) {
            anchors.stage(request, anchor)?;
            anchors.commit(request, false)?;
        }
        let retained = Qwen35RetainedPrefix {
            tokens,
            spec: live.spec,
            draft_prefix: live.draft_prefix,
            pictures,
            saved: SavedRows::default(),
        };
        let live_draft = live.draft;
        Ok(Qwen35SlotSpill {
            source_slot: u32::MAX,
            kv: spill,
            retained,
            anchor: anchors,
            live_draft,
        })
    }
}
