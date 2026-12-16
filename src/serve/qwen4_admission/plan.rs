//! One prospective owner per allocation. All byte fields include shared Metal
//! storage once; Metal is a subset, never added to the unified total.
use super::{cache, mtp, ple, Commitment, VerifiedSet};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

// L2 admits one serialized graph and reader with a bounded prefill window.
// Slots can all have outstanding transactions, including at a speculative cut.
const WINDOW: usize = 128;
const CUTS: usize = 8;

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Weights {
    pub body: u64,
    pub shared_embedding_and_head: u64,
    pub native_mtp: u64,
    pub projector: u64,
    pub prepared_planes: u64,
    pub largest_root: u64,
}

impl Weights {
    pub fn from_set(set: &VerifiedSet, source: &mtp::Source, page: usize) -> Result<Self> {
        let draft = source.placement();
        let mut largest_root = draft.largest_root as u64;
        let mut mapped = |file: &mlx_native::GgufFile, exclude: Option<&str>| -> Result<u64> {
            let mut total = 0_u64;
            for name in file.tensor_names() {
                if Some(name) == exclude {
                    continue;
                }
                let root = mtp::mapped_root_bytes(file, name, page)? as u64;
                largest_root = largest_root.max(root);
                total = total
                    .checked_add(root)
                    .context("Qwen4 mapped size overflow")?;
            }
            Ok(total)
        };
        // C2 verifies every BF16 layout. D1 owns the appended block and both
        // untied vocabulary tables; L1 alone owns the table's placement.
        let body = mapped(set.text(), Some(ple::TABLE))?
            .checked_sub(draft.total() as u64)
            .context("Qwen4 MTP roots exceed text ownership")?;
        let projector = mapped(set.projector().context("missing Qwen4 projector")?, None)?;
        Ok(Self {
            body,
            shared_embedding_and_head: draft.shared_bytes as u64,
            native_mtp: draft.draft_bytes as u64,
            projector,
            prepared_planes: crate::inference::models::qwen4exp::forward::Source::exact_planes(
                set,
                page,
                source.descriptor().block,
                None,
            )? as u64,
            largest_root,
        })
    }
}

/// These are planning identities for an empty, unpacked slot, not a cache key
/// for any conversation. Never expose the plan to a runtime or anchor store.
pub(super) fn geometry(draft: &mtp::Descriptor) -> Result<cache::Plan> {
    capacity_plan(
        &draft.profile,
        draft.model_set,
        draft.token_map,
        draft.fingerprint()?,
    )
}

fn capacity_plan(
    profile: &str,
    model_set: [u8; 32],
    tokenizer: [u8; 32],
    draft: [u8; 32],
) -> Result<cache::Plan> {
    let domain = |s: &str| -> [u8; 32] { Sha256::digest(s.as_bytes()).into() };
    let identity = cache::Identity {
        conversation: domain("qwen4exp.l2.capacity-only"),
        generation: 0,
        model_set,
        profile: domain(profile),
        tokenizer,
        encoding: domain("qwen4exp.original-bpe"),
        media: None,
        numerics: domain("qwen4exp.bf16.f32-recurrent"),
        precision: cache::Precision::Bf16,
        sampling: domain("qwen4exp.l2.provisional-codecs"),
        native_mtp: Some(draft),
        external_draft: None,
        steering: Vec::new(),
        graft: None,
        extensions: extensions(),
        packed: false,
    };
    match profile {
        "qwen4exp-bf16" => cache::Plan::new(&identity),
        #[cfg(test)]
        "qwen4exp-b2-bf16" => cache::tests::tiny(&identity),
        other => anyhow::bail!("unsupported Qwen4 admission profile: {other}"),
    }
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
        // One full host image per slot. Its codec is contiguous, without
        // the allocation padding of live device planes.
        slot.anchor = (payload + cache::Anchor::OVERHEAD).next_multiple_of(page) as u64;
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

impl Profile<'_> {
    pub fn charge(&self, budget: ple::Budget, page: usize) -> Result<(Terms, Commitment)> {
        super::operator_settings::validate_max_slots(self.slots).map_err(anyhow::Error::msg)?;
        let slots = u64::from(self.slots);
        let tokens = self
            .context
            .min(if self.slots == 1 { 256 } else { WINDOW })
            .min(mlx_native::ops::grouped_delta::MAX_ROWS as usize);
        let envelope = ple::Envelope {
            budget,
            tokens,
            boundaries: tokens.min(CUTS),
            precision: cache::Precision::Bf16,
        };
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
        let logits = (tokens * crate::core::qwen4_encoding::VOCAB as usize * 4)
            .next_multiple_of(page) as u64;
        let provisional = Provisional {
            graph_scratch: 2 << 30,
            media_workspace: 512 << 20,
            decode_staging: 3 * logits,
            allocator_driver_and_metadata: 1 << 30,
            slot_spill: self.spill,
            lcp_registry: self.lcp,
            codecs_per_slot: extensions(),
        };
        let weights = self.weights;
        let model_file_bytes = sum(&[
            weights.body,
            weights.shared_embedding_and_head,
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
            drafter_bytes: weights.native_mtp,
            plane_bytes: weights.prepared_planes,
            kv_budget_bytes: all_slots_committed + extra_kv_promise,
            scratch_bytes,
            ..Default::default()
        };
        let peak = sum(&[
            model_file_bytes,
            commitment.drafter_bytes,
            commitment.plane_bytes,
            commitment.kv_budget_bytes,
            scratch_bytes,
        ])?;
        let metal_subset = sum(&[
            weights.body,
            weights.shared_embedding_and_head,
            weights.native_mtp,
            weights.projector,
            weights.prepared_planes,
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

/// Before a pinned Hub weight transfer the C2 page offsets do not exist yet.
/// Upper-bound the eventual mapping instead of admitting from a model label.
/// Every actual mapping still needs a new ordinary L2 reservation.
pub(super) fn before_transfer(
    weights: u64,
    config: &super::EngineConfig,
    limits: &super::Limits,
) -> Result<u64> {
    use crate::input::config_parser::qwen4::{PART_ROWS, TABLE_PARTS};
    let context =
        super::operator_settings::resolve_context_length(1_048_576, config.requested_context)
            .map_err(anyhow::Error::msg)?
            .effective_tokens as usize;
    let page = limits.live.page;
    let tokens = context
        .min(256)
        .min(mlx_native::ops::grouped_delta::MAX_ROWS as usize);
    let envelope = ple::Envelope {
        budget: limits.live.budget(0),
        tokens,
        boundaries: tokens.min(CUTS),
        precision: cache::Precision::Bf16,
    };
    let domain = Sha256::digest(b"qwen4exp.hub.capacity-only").into();
    let plan = capacity_plan("qwen4exp-bf16", domain, domain, domain)?;
    let slot = Slot::new(&plan, context, envelope, page)?;
    ensure!(
        limits.kv_ceiling.is_none_or(|n| n >= slot.committed),
        "Qwen4 Hub transfer exceeds KV cache budget"
    );
    // BF16 source includes projector, native MTP and PLE. Only the SSD
    // placement can subtract the table. One read may straddle two pages.
    let table = (PART_ROWS * TABLE_PARTS * 128 * 2) as u64;
    let resident = if config.experimental_qwen4_ple == Some(ple::Placement::SsdPrefetch) {
        weights
            .checked_sub(table)
            .context("invalid Qwen4 source extent")?
    } else {
        weights
    };
    // 2048 mapped roots exceeds the B1 catalog; allow unaligned ends on
    // both sides. Charge the same graph, vision, driver and logits as
    // placement. A 256-row logits window no longer fits a 4 GiB aggregate.
    let logits =
        (tokens * crate::core::qwen4_encoding::VOCAB as usize * 4).next_multiple_of(page) as u64;
    let peak = sum(&[
        resident,
        4096 * page as u64,
        (tokens * 16 * 2 * page) as u64,
        (4 << 30).max((2 << 30) + (512 << 20) + (1 << 30) + 3 * logits),
        slot.committed.max(limits.kv_ceiling.unwrap_or(0)),
        slot.anchor,
        slot.pending_except_ple,
        slot.pending_ple,
        config.lcp_resume_budget.bytes(),
        config
            .slot_spill_budget_bytes
            .unwrap_or(super::operator_settings::DEFAULT_SLOT_SPILL_BUDGET_BYTES),
    ])?;
    ensure!(
        peak <= limits.effective_peak_limit,
        "Qwen4 Hub transfer refused: projected peak {peak} exceeds {}",
        limits.effective_peak_limit
    );
    ensure!(
        limits.live.max_buffer_bytes >= slot.largest_buffer.max(4 << 30),
        "Qwen4 Hub transfer refused: insufficient maxBufferLength"
    );
    Ok(peak)
}
