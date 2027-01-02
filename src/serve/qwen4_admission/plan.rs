//! One prospective owner per allocation. All byte fields include shared Metal
//! storage once; Metal is a subset, never added to the unified total.
use super::{cache, ple, Commitment, Files, Source};
use crate::inference::models::qwen4exp::files;
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

const CUTS: usize = 4;

/// Saved rows per conversation from which a changed prompt can continue.
pub(in crate::serve) const MARKS: usize = 8;

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Weights {
    /// Everything the graph holds, including experts mapped from the file.
    pub body: u64,
    /// The image encoder widened to F32, when a projector is present.
    pub projector: u64,
    pub largest_root: u64,
    /// Matrices unpacked for long prompts, in memory that is set aside for
    /// conversations. They go as soon as conversations need it.
    pub borrowed: u64,
}

impl Weights {
    /// Best first: with the unpacked matrices for long prompts and the small
    /// output matrix for drafts, without the first, and without both. Also
    /// returns the bytes of the unpacked matrices.
    pub fn new(files: &std::sync::Arc<Files>, matrix_units: bool) -> Result<(Vec<Self>, u64)> {
        let source = Source::new(files.clone())?;
        let body = source.weight_bytes()? as u64;
        let sketch = source.sketch_bytes()? as u64;
        let open = if matrix_units { source.open_bytes()? as u64 } else { 0 };
        let mut extras = vec![sketch + open, sketch, 0];
        extras.dedup();
        let projector = files.projector().map_or(0, |p| {
            let file = p.file();
            let elements = |name| file.tensor_info(name).map_or(0, |t| t.shape.iter().product());
            4 * file.tensor_names().into_iter().map(elements).sum::<usize>() as u64
        });
        let weights = |extra| Self {
            body: body + extra,
            projector,
            // The gate and up projections of one layer's experts in BF16.
            largest_root: 1 << 30,
            borrowed: 0,
        };
        Ok((extras.into_iter().map(weights).collect(), open))
    }
}

/// These are planning identities for an empty, unpacked slot, not a cache key
/// for any conversation. Never expose the plan to a runtime or anchor store.
pub(super) fn geometry(model: &files::Descriptor) -> Result<cache::Plan> {
    let domain = |s: &str| -> [u8; 32] { Sha256::digest(s.as_bytes()).into() };
    cache::Plan::new(&cache::Identity {
        conversation: domain("qwen4exp.l2.capacity-only"),
        generation: 0,
        model_set: model.model_set,
        profile: domain("qwen4exp"),
        tokenizer: model.token_map,
        encoding: domain("qwen4exp.original-bpe"),
        media: None,
        numerics: domain("qwen4exp.bf16.f32-recurrent"),
        precision: cache::Precision::Bf16,
        sampling: domain("qwen4exp.l2.provisional-codecs"),
        native_mtp: model.draft,
        external_draft: None,
        steering: Vec::new(),
        graft: None,
        extensions: extensions(),
        packed: false,
    })
}

/// Provisional fixed-width codec limits. G1 charges these at every cut and in
/// every snapshot, not merely at the committed cursor. Real modifiers, media
/// routes and grammar execution remain withheld pending their own gates.
pub(super) fn extensions() -> Vec<cache::Extension> {
    use cache::Auxiliary::*;
    [
        (Grammar, 64 << 10),
        (Penalties, crate::core::qwen4_encoding::VOCAB * 4),
        (StopParser, 64 << 10),
        (TargetRng, 256),
        (DraftRng, 256),
        (Modifier, 64 << 10),
    ]
    .into_iter()
    .map(|(kind, bytes)| cache::Extension {
        kind,
        schema: Sha256::digest(format!("qwen4exp.l2.bound.{kind:?}.{bytes}")).into(),
        bytes,
    })
    .collect()
}

#[derive(Debug, Default, Serialize)]
pub(super) struct Slot {
    pub full_kv: u64,
    pub pooled_index_and_raw_tails: u64,
    pub recurrent_f32: u64,
    pub convolution: u64,
    pub positions_and_hashes: u64,
    pub draft_and_capture: u64,
    pub provisional_codecs: u64,
    pub cache_padding: u64,
    pub committed: u64,
    pub pending_except_ple: u64,
    pub pending_ple: u64,
    /// Bytes one window may bring, wherever they are written.
    pub window_payload: u64,
    pub anchor: u64,
    pub metal: u64,
    pub largest_buffer: u64,
}

impl Slot {
    fn new(plan: &cache::Plan, context: usize, window: ple::Envelope, page: usize) -> Result<Self> {
        let mut slot = Self::default();
        let payload = plan.bytes(context, true)?.total()?;
        let mark = plan.prompt_bytes()?.next_multiple_of(page);
        slot.anchor = (mark * MARKS) as u64;
        for &plane in plan.planes() {
            use cache::Component::*;
            let n = plane.capacity(context, false) * plane.row_bytes;
            let component = match plane.component {
                Keys(_) | Values(_) => &mut slot.full_kv,
                Pools(_) | RawTail(_) => &mut slot.pooled_index_and_raw_tails,
                Recurrent(_) => &mut slot.recurrent_f32,
                Convolution(_) | PleConvolution => &mut slot.convolution,
                Positions(_) | PleHashes => &mut slot.positions_and_hashes,
                PreMixer => &mut slot.draft_and_capture,
                Extension(_) => &mut slot.provisional_codecs,
            };
            *component += n as u64;
            let allocated = n.next_multiple_of(page) as u64;
            slot.cache_padding += allocated - n as u64;
            slot.committed += allocated;
            slot.window_payload += (plane.pending_rows(window.tokens, window.boundaries) * plane.row_bytes) as u64;
            // The graph writes these to their final place, see `Payload::Placed`.
            let placed = matches!(plane.component, Keys(_) | Values(_) | Pools(_));
            // A window is published at a single boundary.
            let rows = if placed { 0 } else { plane.pending_rows(window.tokens, 1) };
            let pending = (rows * plane.row_bytes).next_multiple_of(page) as u64;
            if matches!(plane.component, PleHashes | PleConvolution) {
                // Borrowed from the reader of the table by the last lane.
                slot.pending_ple += pending;
            } else {
                slot.pending_except_ple += pending;
                if plane.precision.is_some() {
                    slot.metal += pending;
                    slot.largest_buffer = slot.largest_buffer.max(pending);
                }
            }
            if plane.precision.is_some() {
                slot.metal += allocated;
                slot.largest_buffer = slot.largest_buffer.max(n as u64);
            }
        }
        ensure!(
            slot.committed - slot.cache_padding == payload as u64,
            "G1 cache geometry mismatch"
        );
        Ok(slot)
    }
}

#[derive(Debug, Serialize)]
pub(super) struct Provisional {
    pub graph_scratch: u64,
    pub media_workspace: u64,
    pub decode_staging: u64,
    pub allocator_driver_and_metadata: u64,
    pub stash: u64,
    pub parked: u64,
    pub codecs_per_slot: Vec<cache::Extension>,
}

#[derive(Debug, Serialize)]
pub(super) struct Terms {
    pub parts: bool,
    pub weights: Weights,
    pub ple: ple::Charge,
    pub per_slot: Slot,
    pub provisional: Provisional,
    pub all_slots_committed: u64,
    pub extra_kv_promise: u64,
    pub all_slots_pending_except_reader: u64,
    pub all_slots_anchors: u64,
    pub peak: u64,
    pub metal_subset: u64,
    pub largest_buffer: u64,
}

/// The workspace for short windows between the parts of a long one.
pub(super) const BESIDE: u64 = 1 << 29;

pub(super) struct Profile<'a> {
    pub weights: Weights,
    pub table: &'a ple::Descriptor,
    pub cache: &'a cache::Plan,
    pub placement: ple::Placement,
    pub context: usize,
    pub slots: u32,
    pub kv_limit: Option<u64>,
    /// Decoded pictures and the encoder's memory for the largest one.
    pub media: u64,
    pub stash: u64,
    /// Most for conversations that no slot holds: `stash`, and what the slots
    /// do not use yet.
    pub parked: u64,
    pub matrix_units: bool,
    /// Most rows of one window.
    pub window: usize,
    /// Answers go on between the parts of a long window; see `Graph::part`.
    pub parts: bool,
}

fn sum(terms: &[u64]) -> Result<u64> {
    terms.iter().try_fold(0_u64, |total, term| {
        total
            .checked_add(*term)
            .context("Qwen4 commitment overflow")
    })
}

fn envelope(context: usize, slots: u32, window: usize, budget: ple::Budget) -> Result<ple::Envelope> {
    super::operator_settings::validate_max_slots(slots).map_err(anyhow::Error::msg)?;
    let tokens = context.min(window);
    Ok(ple::Envelope {
        budget,
        tokens,
        boundaries: tokens.min(CUTS),
    })
}

fn logits_bytes(tokens: usize, page: usize) -> u64 {
    (tokens * crate::core::qwen4_encoding::VOCAB as usize * 4).next_multiple_of(page) as u64
}

impl Profile<'_> {
    pub fn charge(&self, budget: ple::Budget, page: usize) -> Result<(Terms, Commitment)> {
        let envelope = envelope(self.context, self.slots, self.window, budget)?;
        let slots = u64::from(self.slots);
        let ple = self.table.charge(self.placement, envelope)?;
        ensure!(
            ple.model_set == self.cache.model_set(),
            "Qwen4 PLE/cache identity mismatch"
        );
        let per_slot = Slot::new(self.cache, self.context, envelope, page)?;
        let all_slots_committed = per_slot.committed * slots;
        let all_slots_anchors = per_slot.anchor * slots;
        // The final lane borrows L1's hashes and pending convolution directly.
        // Earlier lanes retain those spans independently until atomic publish.
        let all_slots_pending_except_reader =
            per_slot.pending_except_ple * slots + per_slot.pending_ple * (slots - 1);
        let extra_kv_promise = self
            .kv_limit
            .unwrap_or(0)
            .saturating_sub(all_slots_committed);
        // Not measured high-water marks. One shared graph workspace, a bounded
        // media tile, target + draft F32 logits and one host sampling copy,
        // and a separate process allowance, in addition to the B3 reserve.
        let logits = logits_bytes(crate::inference::models::qwen4exp::forward::EMITTED, page);
        let provisional = Provisional {
            // Matrix units read the index blocks in F16, which grow with the
            // context.
            // The widest window needs 3.9 GiB, with the second workspace.
            graph_scratch: (17 << 27) * self.window.div_ceil(crate::inference::models::qwen4exp::forward::WINDOW) as u64
                // The parts need a second, small workspace. What is counted for
                // the widest window has room for it.
                + if self.parts && self.window <= crate::inference::models::qwen4exp::forward::WINDOW {
                    BESIDE
                } else {
                    0
                }
                + if self.matrix_units {
                    (self.context as u64 / 4).next_power_of_two() * 256
                } else {
                    0
                },
            media_workspace: self.media,
            decode_staging: 3 * logits,
            allocator_driver_and_metadata: 1 << 30,
            stash: self.stash,
            parked: self.parked,
            codecs_per_slot: extensions(),
        };
        let weights = self.weights;
        let model_file_bytes = sum(&[
            weights.body,
            weights.projector,
            ple.resident_pages_bytes as u64,
        ])?;
        let scratch_bytes = sum(&[
            (ple.unified_bytes - ple.resident_pages_bytes) as u64,
            all_slots_pending_except_reader,
            all_slots_anchors,
            provisional.graph_scratch,
            provisional.media_workspace,
            provisional.decode_staging,
            provisional.allocator_driver_and_metadata,
            provisional.stash,
        ])?;
        let commitment = Commitment {
            model_file_bytes,
            kv_budget_bytes: all_slots_committed + extra_kv_promise,
            scratch_bytes,
            ..Default::default()
        };
        let peak = sum(&[
            model_file_bytes,
            commitment.kv_budget_bytes,
            scratch_bytes,
        ])?;
        let metal_subset = sum(&[
            weights.body,
            weights.projector,
            ple.metal_bytes as u64,
            per_slot.metal * slots,
            provisional.graph_scratch,
            provisional.media_workspace,
            2 * logits,
        ])?;
        let largest_buffer = weights
            .largest_root
            .max(ple.max_buffer_bytes as u64)
            .max(per_slot.largest_buffer)
            .max(provisional.graph_scratch)
            .max(provisional.media_workspace)
            .max(logits);
        Ok((
            Terms {
                parts: self.parts,
                weights,
                ple,
                per_slot,
                provisional,
                all_slots_committed,
                extra_kv_promise,
                all_slots_pending_except_reader,
                all_slots_anchors,
                peak,
                metal_subset,
                largest_buffer,
            },
            commitment,
        ))
    }
}
