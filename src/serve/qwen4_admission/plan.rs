//! One prospective owner per allocation. All byte fields include shared Metal
//! storage once; Metal is a subset, never added to the unified total.
use super::{cache, ple, Commitment, Files, Source};
use crate::inference::models::qwen4exp::files;
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

// L2 admits one serialized graph and reader with a bounded prefill window.
// Slots can all have outstanding transactions, including at a speculative cut.
const WINDOW: usize = 128;
const SERIAL_WINDOW: usize = 256;
const CUTS: usize = 8;

// Keep one window of editable suffix on multi-window prompts. Count back
// from the end, not from a grid boundary: prompts can have ragged tails.
pub(in crate::serve) fn ancestor_cut(prompt: usize) -> Option<usize> {
    (prompt > SERIAL_WINDOW + 1).then(|| prompt - WINDOW)
}

pub(super) fn mark_count(context: usize) -> usize {
    1 + usize::from(ancestor_cut(context).is_some())
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Weights {
    /// Everything the graph holds, including experts mapped from the file.
    pub body: u64,
    /// The image encoder widened to F32, when a projector is present.
    pub projector: u64,
    pub largest_root: u64,
}

impl Weights {
    pub fn new(files: &std::sync::Arc<Files>) -> Result<Self> {
        let body = Source::new(files.clone())?.weight_bytes()? as u64;
        let projector = files.projector().map_or(0, |p| {
            let file = p.file();
            let elements = |name| file.tensor_info(name).map_or(0, |t| t.shape.iter().product());
            4 * file.tensor_names().into_iter().map(elements).sum::<usize>() as u64
        });
        Ok(Self {
            body,
            projector,
            // The gate and up projections of one layer's experts in BF16.
            largest_root: 1 << 30,
        })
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
        native_mtp: None,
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
    pub anchor: u64,
    pub metal: u64,
    pub largest_buffer: u64,
}

impl Slot {
    fn new(plan: &cache::Plan, context: usize, window: ple::Envelope, page: usize) -> Result<Self> {
        let mut slot = Self::default();
        let payload = plan.bytes(context, true)?.total()?;
        // Separate allocations for the last-logit mark and optional ancestor.
        let mark = plan.prompt_bytes()?.next_multiple_of(page);
        slot.anchor = (mark * mark_count(context)) as u64;
        for &plane in plan.planes() {
            use cache::Component::*;
            let n = plane.capacity(context, false) * plane.row_bytes;
            let component = match plane.component {
                Keys(_) | Values(_) => &mut slot.full_kv,
                Pools(_) | RawTail(_) => &mut slot.pooled_index_and_raw_tails,
                Recurrent(_) => &mut slot.recurrent_f32,
                Convolution(_) | PleConvolution => &mut slot.convolution,
                Positions(_) | PleHashes => &mut slot.positions_and_hashes,
                PreMixer | MtpHidden => &mut slot.draft_and_capture,
                Extension(_) => &mut slot.provisional_codecs,
            };
            *component += n as u64;
            let allocated = n.next_multiple_of(page) as u64;
            slot.cache_padding += allocated - n as u64;
            slot.committed += allocated;
            let rows = plane.pending_rows(window.tokens, window.boundaries);
            let pending = rows * plane.row_bytes;
            let borrowed = matches!(plane.component, PleHashes | PleConvolution);
            if borrowed {
                // One hash span and one tail span, not a new allocation per cut.
                slot.pending_ple += pending.next_multiple_of(page) as u64;
            } else {
                // At most one allocation per cut. Fixed planes are repeated
                // in full. For append ranges allow every split a partial page.
                let pages = if rows == window.boundaries {
                    plane.row_bytes.next_multiple_of(page) * rows
                } else {
                    pending.next_multiple_of(page) + (window.boundaries - 1) * page
                };
                slot.pending_except_ple += pages as u64;
                if plane.precision.is_some() {
                    slot.metal += pages as u64;
                    slot.largest_buffer = slot.largest_buffer.max(pending as u64);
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
    pub slot_spill: u64,
    pub lcp_registry: u64,
    pub codecs_per_slot: Vec<cache::Extension>,
}

#[derive(Debug, Serialize)]
pub(super) struct Terms {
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

pub(super) struct Profile<'a> {
    pub weights: Weights,
    pub table: &'a ple::Descriptor,
    pub cache: &'a cache::Plan,
    pub placement: ple::Placement,
    pub context: usize,
    pub slots: u32,
    pub kv_limit: Option<u64>,
    pub spill: u64,
    pub lcp: u64,
}

fn sum(terms: &[u64]) -> Result<u64> {
    terms.iter().try_fold(0_u64, |total, term| {
        total
            .checked_add(*term)
            .context("Qwen4 commitment overflow")
    })
}

fn envelope(context: usize, slots: u32, budget: ple::Budget) -> Result<ple::Envelope> {
    super::operator_settings::validate_max_slots(slots).map_err(anyhow::Error::msg)?;
    let tokens = context
        .min(if slots == 1 { SERIAL_WINDOW } else { WINDOW })
        .min(mlx_native::ops::grouped_delta::MAX_ROWS as usize);
    Ok(ple::Envelope {
        budget,
        tokens,
        boundaries: tokens.min(CUTS),
        precision: cache::Precision::Bf16,
    })
}

fn logits_bytes(tokens: usize, page: usize) -> u64 {
    (tokens * crate::core::qwen4_encoding::VOCAB as usize * 4).next_multiple_of(page) as u64
}

impl Profile<'_> {
    pub fn charge(&self, budget: ple::Budget, page: usize) -> Result<(Terms, Commitment)> {
        let envelope = envelope(self.context, self.slots, budget)?;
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
        // Not measured high-water marks. One shared graph workspace,
        // target + draft F32 logits and one host sampling copy,
        // and a separate process allowance, in addition to the B3 reserve.
        let logits = logits_bytes(envelope.tokens, page);
        let provisional = Provisional {
            graph_scratch: 2 << 30,
            // One decoded image and the features of one image per slot.
            media_workspace: if self.weights.projector == 0 { 0 } else { 1 << 30 },
            decode_staging: 3 * logits,
            allocator_driver_and_metadata: 1 << 30,
            slot_spill: self.spill,
            lcp_registry: self.lcp,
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
            provisional.slot_spill,
            provisional.lcp_registry,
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
