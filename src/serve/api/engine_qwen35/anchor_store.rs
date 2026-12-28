use anyhow::{anyhow, Result};
use mlx_native::{MlxBuffer, MlxDevice};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    LazyLock, Mutex,
};
use std::time::Duration;

use crate::inference::models::qwen35::kv_cache::{
    HybridKvSlotAnchor, HybridKvSlotSpillRestoreReceipt,
};
use crate::inference::spec_decode::dflash2::runtime::{DFlash2LaneCheckpoint, DFlash2Runtime};
use crate::inference::vision::PromptPictures;
use std::sync::Arc;

pub(in crate::serve::api) type DraftRestore<'a> =
    Option<(&'a MlxDevice, &'a mut DFlash2Runtime)>;

pub(in crate::serve::api) fn draft_owned_bytes(image: &DFlash2LaneCheckpoint) -> usize {
    image.owned_bytes().saturating_add(2 * std::mem::size_of::<usize>())
}

#[derive(Debug)]
pub(in crate::serve::api) struct DFlash2CheckpointIncompatible(pub &'static str);

impl std::fmt::Display for DFlash2CheckpointIncompatible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Qwen paired draft checkpoint incompatible: {}", self.0)
    }
}
impl std::error::Error for DFlash2CheckpointIncompatible {}

use super::{Qwen35DraftPrefix, Qwen35SpecPrefixBoundary};

#[derive(Clone)]
pub(in crate::serve::api) struct Qwen35Anchor {
    pub id: u64,
    pub request: u64,
    pub prompt_tokens: Vec<u32>,
    pub kv: HybridKvSlotAnchor,
    pub prefill_logits: Vec<f32>,
    pub pictures: PromptPictures,
    pub spec: Option<Qwen35SpecPrefixBoundary>,
    pub draft: Option<Arc<DFlash2LaneCheckpoint>>,
    /// Pending target capture retained only for lifecycle accounting. It can
    /// never replace the K1 rollback parent or be restored.
    pub discard_only: bool,
    pub draft_prefix: Qwen35DraftPrefix,
}

impl Qwen35Anchor {
    pub fn owned(&self) -> AnchorOwnedBytes {
        AnchorOwnedBytes {
            payload_image: self.kv.total_bytes()
                .saturating_add(self.draft.as_ref().map_or(0, |image| draft_owned_bytes(image))),
            logits: self
                .prefill_logits
                .len()
                .saturating_mul(std::mem::size_of::<f32>()),
            hidden: self
                .spec
                .as_ref()
                .map_or(0, |spec| spec.pending_target_hidden.data_byte_len()),
            tokens: self
                .prompt_tokens
                .len()
                .saturating_mul(std::mem::size_of::<u32>()),
            metadata: std::mem::size_of::<Self>(),
        }
    }

    pub fn owned_bytes(&self) -> usize {
        self.owned().total()
    }
}

/// Copy a speculative hidden-row view into a right-sized owner before an
/// anchor retains it. MTP prefill and verify return row views into multi-row
/// outputs; retaining such a view would pin the whole transient allocation
/// and make the anchor's byte accounting false.
pub(in crate::serve::api) fn owned_spec_boundary(
    device: &MlxDevice,
    token_count: usize,
    hidden: &MlxBuffer,
) -> Result<Qwen35SpecPrefixBoundary> {
    let pending_target_hidden = if hidden.byte_len() == hidden.data_byte_len() {
        hidden.clone()
    } else {
        let mut owned = device
            .alloc_buffer(
                hidden.data_byte_len(),
                hidden.dtype(),
                hidden.shape().to_vec(),
            )
            .map_err(|error| anyhow!("allocate Qwen anchor speculative hidden: {error}"))?;
        owned
            .as_mut_slice::<u8>()
            .map_err(|error| anyhow!("map Qwen anchor speculative hidden destination: {error}"))?
            .copy_from_slice(
                hidden.as_slice::<u8>().map_err(|error| {
                    anyhow!("map Qwen anchor speculative hidden source: {error}")
                })?,
            );
        owned
    };
    Ok(Qwen35SpecPrefixBoundary {
        token_count,
        pending_target_hidden,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::serve::api) struct AnchorOwnedBytes {
    pub payload_image: usize,
    pub logits: usize,
    pub hidden: usize,
    pub tokens: usize,
    pub metadata: usize,
}

impl AnchorOwnedBytes {
    pub fn total(self) -> usize {
        self.payload_image
            .saturating_add(self.logits)
            .saturating_add(self.hidden)
            .saturating_add(self.tokens)
            .saturating_add(self.metadata)
    }

    fn add(&mut self, add: Self) {
        self.payload_image = self.payload_image.saturating_add(add.payload_image);
        self.logits = self.logits.saturating_add(add.logits);
        self.hidden = self.hidden.saturating_add(add.hidden);
        self.tokens = self.tokens.saturating_add(add.tokens);
        self.metadata = self.metadata.saturating_add(add.metadata);
    }
}

fn incremental_owned(anchor: &Qwen35Anchor, earlier: &[Qwen35Anchor]) -> AnchorOwnedBytes {
    let mut owned = anchor.owned();
    if earlier.iter().any(|old| anchor.kv.shares_payload_owner_with(&old.kv)) {
        owned.payload_image = owned.payload_image.saturating_sub(anchor.kv.total_bytes());
    }
    if let Some(image) = &anchor.draft {
        if earlier.iter().filter_map(|old| old.draft.as_ref())
            .any(|old| Arc::ptr_eq(image, old)) {
            owned.payload_image = owned.payload_image.saturating_sub(draft_owned_bytes(image));
        }
    }
    if let Some(spec) = &anchor.spec {
        let hidden = &spec.pending_target_hidden;
        if earlier.iter().filter_map(|old| old.spec.as_ref()).any(|old| {
            let previous = &old.pending_target_hidden;
            match (hidden.root_origin_snapshot(), previous.root_origin_snapshot()) {
                (mlx_native::RootOriginSnapshot::KnownNative { id: left, .. },
                 mlx_native::RootOriginSnapshot::KnownNative { id: right, .. }) => left == right,
                _ => std::ptr::eq(&**hidden.metal_buffer(), &**previous.metal_buffer()),
            }
        }) {
            owned.hidden = 0;
        }
    }
    owned
}

pub(in crate::serve::api) fn anchor_non_payload_bytes(
    token_count: usize,
    logits_count: usize,
    hidden_bytes: usize,
) -> Result<usize> {
    token_count
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|tokens| {
            logits_count
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|logits| tokens.checked_add(logits))
        })
        .and_then(|bytes| bytes.checked_add(hidden_bytes))
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Qwen35Anchor>()))
        .ok_or_else(|| anyhow!("Qwen anchor owned-byte estimate overflow"))
}

pub(in crate::serve::api) fn record_anchor_capture_skipped_quota() {
    ANCHOR_TELEMETRY
        .capture_skipped_quota
        .fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::serve::api) struct Qwen35AnchorGauge {
    pub slot: usize,
    pub committed_count: usize,
    pub committed: AnchorOwnedBytes,
    pub pending: AnchorOwnedBytes,
}

static ANCHOR_GAUGES: LazyLock<Mutex<Vec<Qwen35AnchorGauge>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

pub(in crate::serve::api) fn anchor_gauges() -> Vec<Qwen35AnchorGauge> {
    ANCHOR_GAUGES
        .lock()
        .expect("Qwen anchor gauge lock poisoned")
        .clone()
}

pub(in crate::serve::api) struct Qwen35AnchorTelemetry {
    pub captures_staged: AtomicU64,
    pub capture_skipped_oversized_owner: AtomicU64,
    pub capture_skipped_quota: AtomicU64,
    pub committed: AtomicU64,
    pub equality_hits: AtomicU64,
    pub restore_refused: AtomicU64,
    pub restore_refusals_by_reason: [AtomicU64; 5],
    pub tombstoned_cursor: AtomicU64,
    pub tombstoned_cold_reset: AtomicU64,
    pub evicted: AtomicU64,
    pub restores_by_rank: [AtomicU64; 8],
    pub snapshot_count: AtomicU64,
    pub snapshot_nanos: AtomicU64,
    pub restore_count: AtomicU64,
    pub restore_nanos: AtomicU64,
}

pub(in crate::serve::api) static ANCHOR_TELEMETRY: Qwen35AnchorTelemetry = Qwen35AnchorTelemetry {
    captures_staged: AtomicU64::new(0),
    capture_skipped_oversized_owner: AtomicU64::new(0),
    capture_skipped_quota: AtomicU64::new(0),
    committed: AtomicU64::new(0),
    equality_hits: AtomicU64::new(0),
    restore_refused: AtomicU64::new(0),
    restore_refusals_by_reason: [const { AtomicU64::new(0) }; 5],
    tombstoned_cursor: AtomicU64::new(0),
    tombstoned_cold_reset: AtomicU64::new(0),
    evicted: AtomicU64::new(0),
    restores_by_rank: [const { AtomicU64::new(0) }; 8],
    snapshot_count: AtomicU64::new(0),
    snapshot_nanos: AtomicU64::new(0),
    restore_count: AtomicU64::new(0),
    restore_nanos: AtomicU64::new(0),
};

pub(in crate::serve::api) fn record_anchor_snapshot(elapsed: Duration) {
    ANCHOR_TELEMETRY
        .snapshot_count
        .fetch_add(1, Ordering::Relaxed);
    ANCHOR_TELEMETRY.snapshot_nanos.fetch_add(
        u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

pub(in crate::serve::api) fn record_anchor_restore(elapsed: Duration) {
    ANCHOR_TELEMETRY
        .restore_count
        .fetch_add(1, Ordering::Relaxed);
    ANCHOR_TELEMETRY.restore_nanos.fetch_add(
        u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

pub(in crate::serve::api) fn record_anchor_restore_refused() {
    ANCHOR_TELEMETRY
        .restore_refused
        .fetch_add(1, Ordering::Relaxed);
    ANCHOR_TELEMETRY.restore_refusals_by_reason[AnchorRestoreRefusal::Validation as usize]
        .fetch_add(1, Ordering::Relaxed);
}

pub(in crate::serve::api) fn record_anchor_equality_hit() {
    ANCHOR_TELEMETRY
        .equality_hits
        .fetch_add(1, Ordering::Relaxed);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve::api) struct AnchorTicket {
    origin: u64,
    epoch: u64,
    anchor_id: u64,
    operation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve::api) enum AnchorRestoreRefusal {
    Poisoned,
    Transaction,
    Unavailable,
    Stale,
    Validation,
}

impl AnchorRestoreRefusal {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Poisoned => "poisoned",
            Self::Transaction => "transaction",
            Self::Unavailable => "unavailable",
            Self::Stale => "stale",
            Self::Validation => "validation",
        }
    }

    fn counted(self) -> anyhow::Error {
        ANCHOR_TELEMETRY.restore_refused.fetch_add(1, Ordering::Relaxed);
        ANCHOR_TELEMETRY.restore_refusals_by_reason[self as usize].fetch_add(1, Ordering::Relaxed);
        self.into()
    }
}

impl std::fmt::Display for AnchorRestoreRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Qwen anchor restore refused: {}", self.label())
    }
}
impl std::error::Error for AnchorRestoreRefusal {}

/// Keep construction tickets live across prefill's possible boundary snapshots.
/// The owning worker is synchronous; no caller can publish a pending anchor
/// until every ticket in this scope has closed. Uses the scheduled handle slice
/// rather than allocating a second ticket/owner collection.
pub(in crate::serve::api) fn capture_during_prefill<T>(
    stores: &mut [Qwen35AnchorStore],
    handles: &[crate::serve::scheduler::SlotHandle],
    run: impl FnOnce() -> T,
) -> Result<T> {
    for (opened, handle) in handles.iter().enumerate() {
        if let Err(error) = stores[handle.slot_id.0 as usize].begin_capture() {
            for earlier in &handles[..opened] {
                let store = &mut stores[earlier.slot_id.0 as usize];
                let (_, ticket) = store.transaction.expect("opened by this scope");
                store.finish_capture(ticket)?;
            }
            return Err(error);
        }
    }
    let result = run();
    for handle in handles {
        let store = &mut stores[handle.slot_id.0 as usize];
        let (_, ticket) = store.transaction.expect("prefill construction retains its ticket");
        store.finish_capture(ticket)?;
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve::api) enum AnchorTransaction {
    Capture,
    Restore,
}

#[derive(Clone)]
pub(in crate::serve::api) struct Qwen35AnchorStore {
    keep: usize,
    quota_bytes: Option<usize>,
    metric_slot: usize,
    origin: u64,
    epoch: u64,
    next_id: u64,
    poisoned: bool,
    committed: Vec<Qwen35Anchor>,
    pending: Option<Qwen35Anchor>,
    /// Shorter prefixes of the pending prompt, taken while it was read.
    passed: Vec<Qwen35Anchor>,
    /// The slot went back behind its newest checkpoint and has none since.
    went_back: bool,
    transaction: Option<(AnchorTransaction, AnchorTicket)>,
    restore_rank: Option<usize>,
    next_operation: u64,
}

impl Qwen35AnchorStore {
    pub(crate) fn include_carry_owners(
        &self, owners: &mut crate::inference::models::qwen35::carry_memory::CarryOwners,
    ) {
        for anchor in self.committed.iter().chain(&self.passed).chain(self.pending.iter()) {
            if let Some(spec) = anchor.spec.as_ref() {
                owners.include(&spec.pending_target_hidden);
            }
            if let Some(image) = &anchor.draft {
                image.include_carry_owners(owners);
            }
        }
    }

    pub fn new(keep: usize) -> Result<Self> {
        Self::new_for_slot(keep, None, 0)
    }

    pub fn new_with_quota(keep: usize, quota_bytes: Option<usize>) -> Result<Self> {
        Self::new_for_slot(keep, quota_bytes, 0)
    }

    pub fn new_for_slot(
        keep: usize,
        quota_bytes: Option<usize>,
        metric_slot: usize,
    ) -> Result<Self> {
        if !(1..=8).contains(&keep) {
            return Err(anyhow!(
                "HF2Q_QWEN_ANCHOR_DEPTH must be in 1..=8 (got {keep})"
            ));
        }
        if quota_bytes == Some(0) {
            return Err(anyhow!("Qwen anchor quota must be greater than zero"));
        }
        let store = Self {
            keep,
            quota_bytes,
            metric_slot,
            origin: next_origin(),
            epoch: 0,
            next_id: 1,
            poisoned: false,
            committed: Vec::new(),
            pending: None,
            passed: Vec::new(),
            went_back: false,
            transaction: None,
            restore_rank: None,
            next_operation: 1,
        };
        store.publish_gauge();
        Ok(store)
    }

    pub fn empty_like(&self) -> Self {
        Self::new_for_slot(self.keep, self.quota_bytes, self.metric_slot)
            .expect("validated Qwen anchor store")
    }

    pub fn rebind_slot(&mut self, metric_slot: usize) {
        self.metric_slot = metric_slot;
        self.publish_gauge();
    }

    pub fn rebind_restored_checkpoints(
        &mut self, receipt: &HybridKvSlotSpillRestoreReceipt<'_, '_>,
    ) -> Result<()> {
        for anchor in self.committed.iter_mut().chain(self.pending.iter_mut()) {
            receipt.rebind_anchor(&mut anchor.kv)?;
        }
        Ok(())
    }

    pub fn quota_headroom(&self) -> Option<usize> {
        self.quota_bytes
            .map(|quota| quota.saturating_sub(self.committed_owned().total()))
    }

    /// Whether to keep states from the middle of a prompt too. A byte limit
    /// belongs to the ones at its end.
    pub fn keeps_passed(&self) -> bool {
        self.keep > 1 && self.quota_bytes.is_none()
    }

    pub fn is_empty(&self) -> bool {
        self.committed.is_empty() && self.pending.is_none()
    }

    pub fn committed(&self) -> &[Qwen35Anchor] {
        &self.committed
    }

    pub fn pending(&self) -> Option<&Qwen35Anchor> {
        self.pending.as_ref()
    }


    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn open_transaction(&self) -> Option<AnchorTransaction> {
        self.transaction.map(|(kind, _)| kind)
    }

    pub fn begin_capture(&mut self) -> Result<AnchorTicket> {
        anyhow::ensure!(!self.poisoned && self.transaction.is_none(),
            "Qwen anchor capture blocked by open transaction or poison");
        let ticket = AnchorTicket {
            origin: self.origin, epoch: self.epoch, anchor_id: 0,
            operation: self.next_operation,
        };
        self.next_operation = self.next_operation.checked_add(1).expect("Qwen anchor operation overflow");
        self.transaction = Some((AnchorTransaction::Capture, ticket));
        Ok(ticket)
    }

    pub fn finish_capture(&mut self, ticket: AnchorTicket) -> Result<()> {
        anyhow::ensure!(self.transaction == Some((AnchorTransaction::Capture, ticket)),
            "stale Qwen anchor capture ticket");
        self.transaction = None;
        Ok(())
    }

    pub fn abort_transaction(&mut self, ticket: AnchorTicket) -> Result<()> {
        anyhow::ensure!(self.transaction.is_some_and(|(_, open)| open == ticket),
            "stale Qwen anchor transaction ticket");
        self.transaction = None;
        self.restore_rank = None;
        Ok(())
    }

    pub fn keeps_live_parent(&self) -> bool {
        self.keep == 1 && !self.committed.is_empty()
    }
    pub fn deepest(&self) -> Option<&Qwen35Anchor> {
        self.committed.last()
    }

    pub fn deepest_mut(&mut self) -> Option<&mut Qwen35Anchor> {
        self.committed.last_mut()
    }

    pub fn deepest_prefix_of(
        &self,
        prompt: &[u32],
        pictures: &PromptPictures,
    ) -> Option<&Qwen35Anchor> {
        self.deepest_prefix_for_route(prompt, pictures, false)
    }

    pub fn deepest_prefix_for_route(
        &self, prompt: &[u32], pictures: &PromptPictures,
        require_paired: bool,
    ) -> Option<&Qwen35Anchor> {
        if self.poisoned {
            return None;
        }
        self.committed
            .iter()
            .filter(|anchor| {
                super::super::engine::qwen35_state_fits(
                    &anchor.pictures,
                    anchor.prompt_tokens.len(),
                    pictures,
                ) && !anchor.prompt_tokens.is_empty()
                    && (!require_paired || anchor.draft_prefix.maintained())
                    && prompt.starts_with(&anchor.prompt_tokens)
            })
            .max_by_key(|anchor| anchor.prompt_tokens.len())
    }

    /// [`Self::deepest_prefix_of`] for the slot of this store. A request waits
    /// for a busy slot only if it continues that slot's newest checkpoint, not
    /// for an earlier one, such as the end of a system prompt the two share.
    pub fn prefix_in_slot(
        &self, prompt: &[u32], pictures: &PromptPictures, busy: bool,
    ) -> Option<&Qwen35Anchor> {
        let newest = self.deepest().map_or(0, |anchor| anchor.prompt_tokens.len());
        self.deepest_prefix_of(prompt, pictures)
            .filter(|anchor| !busy || (!self.went_back && anchor.prompt_tokens.len() == newest))
    }

    pub fn depth(&self) -> usize {
        self.keep
    }

    pub fn set_depth(&mut self, depth: usize) {
        if depth != self.keep {
            self.keep = depth;
            self.trim();
            self.changed();
        }
    }

    pub fn anchor(&self, id: u64) -> Option<&Qwen35Anchor> {
        self.committed.iter().find(|anchor| anchor.id == id)
    }

    pub fn anchor_mut(&mut self, id: u64) -> Option<&mut Qwen35Anchor> {
        self.committed.iter_mut().find(|anchor| anchor.id == id)
    }

    pub fn stage(&mut self, request: u64, mut anchor: Qwen35Anchor) -> Result<u64> {
        anyhow::ensure!(self.transaction.is_none(), "cannot stage during an open Qwen anchor transaction");
        if self.poisoned {
            return Err(anyhow!("Qwen anchor store is poisoned"));
        }
        if self
            .pending
            .as_ref()
            .is_some_and(|old| old.request != request)
        {
            return Err(anyhow!(
                "Qwen anchor store already has another request pending"
            ));
        }
        anchor.prompt_tokens.shrink_to_fit();
        anchor.prefill_logits.shrink_to_fit();
        anyhow::ensure!(!anchor.discard_only
            || (self.keeps_live_parent() && anchor.draft.is_none()),
            "Qwen discard-only checkpoint requires a retained K1 parent and no draft copy");
        anyhow::ensure!(anchor.discard_only
            || anchor.draft_prefix.maintained() == anchor.draft.is_some(),
            "Qwen checkpoint provenance does not match its owned draft image");
        if let Some(image) = &anchor.draft {
            anyhow::ensure!(image.logical_tokens() == anchor.prompt_tokens.len()
                && image.matches_tokens(&anchor.prompt_tokens),
                "Qwen anchor draft checkpoint token binding mismatch");
        }
        if let Some(spec) = &anchor.spec {
            if spec.pending_target_hidden.byte_len() != spec.pending_target_hidden.data_byte_len() {
                ANCHOR_TELEMETRY
                    .capture_skipped_oversized_owner
                    .fetch_add(1, Ordering::Relaxed);
                return Err(anyhow!(
                    "Qwen anchor speculative hidden owner is not right-sized"
                ));
            }
        }
        let projected = self
            .committed_owned()
            .total()
            .checked_add(incremental_owned(&anchor, &self.committed).total())
            .ok_or_else(|| anyhow!("Qwen anchor owned-byte quota arithmetic overflow"))?;
        if self.quota_bytes.is_some_and(|quota| projected > quota) {
            ANCHOR_TELEMETRY
                .capture_skipped_quota
                .fetch_add(1, Ordering::Relaxed);
            return Err(anyhow!(
                "Qwen anchor capture exceeds slot quota: projected={projected}"
            ));
        }
        anchor.id = self.next_id;
        anchor.request = request;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| anyhow!("Qwen anchor id overflow"))?;
        let id = anchor.id;
        if let Some(shorter) = self.pending.take().filter(|old| {
            self.keeps_passed() && old.prompt_tokens.len() < anchor.prompt_tokens.len()
        }) {
            self.passed.push(shorter);
        }
        self.pending = Some(anchor);
        self.trim();
        self.changed();
        ANCHOR_TELEMETRY
            .captures_staged
            .fetch_add(1, Ordering::Relaxed);
        Ok(id)
    }

    /// Bring the checkpoints down to `keep`, the pending one not counted.
    fn trim(&mut self) {
        while self.committed.len() + self.passed.len() > self.keep {
            // `passed` was read after the committed ones, so this ascends.
            let lengths: Vec<_> = self.committed.iter().chain(&self.passed).chain(&self.pending)
                .map(|anchor| anchor.prompt_tokens.len()).collect();
            use crate::serve::api::engine::restart_points::least_useful;
            // Until the pending prompt is complete, a cancelled request goes
            // back to the newest committed one. The end of the first prompt
            // goes last: early changes and conversations that begin with it
            // start from it.
            let newest = self.pending.as_ref().and(self.committed.len().checked_sub(1));
            let first = self.committed.iter().rposition(|a| a.request == self.committed[0].request);
            let Some(index) = least_useful(&lengths, |i| Some(i) == first || Some(i) == newest)
                .or_else(|| least_useful(&lengths, |i| Some(i) == newest))
            else { break };
            if index < self.committed.len() {
                self.committed.remove(index);
            } else {
                self.passed.remove(index - self.committed.len());
            }
            ANCHOR_TELEMETRY.evicted.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Return whether this completion published a new checkpoint.
    /// A successful full-live continuation may keep the single rollback parent.
    pub fn commit(&mut self, request: u64, preserve_live_parent: bool) -> Result<bool> {
        anyhow::ensure!(self.transaction.is_none(), "cannot commit during an open Qwen anchor transaction");
        let Some(anchor) = self.pending.take() else {
            return Ok(false);
        };
        if anchor.request != request {
            self.pending = Some(anchor);
            return Err(anyhow!("Qwen anchor completion request mismatch"));
        }
        if anchor.discard_only && !(self.keeps_live_parent() && preserve_live_parent) {
            self.pending = Some(anchor);
            return Err(anyhow!("Qwen discard-only checkpoint cannot be published"));
        }
        if self.keep == 1 && preserve_live_parent && !self.committed.is_empty() {
            drop(anchor);
            self.changed();
            return Ok(false);
        }
        for anchor in std::mem::take(&mut self.passed).into_iter().chain([anchor]) {
            let depth = anchor.prompt_tokens.len();
            self.committed
                .retain(|old| old.prompt_tokens.len() != depth);
            self.committed.push(anchor);
        }
        self.committed
            .sort_by_key(|anchor| anchor.prompt_tokens.len());
        self.went_back = false;
        self.trim();
        ANCHOR_TELEMETRY.committed.fetch_add(1, Ordering::Relaxed);
        self.changed();
        Ok(true)
    }

    pub fn discard_pending(&mut self, request: u64) -> bool {
        if self
            .pending
            .as_ref()
            .is_some_and(|anchor| anchor.request == request)
        {
            self.pending = None;
            self.passed.clear();
            self.changed();
            true
        } else {
            false
        }
    }

    pub fn on_cursor_set(&mut self, cursor: usize) {
        let before = self.committed.len() + usize::from(self.pending.is_some());
        self.committed
            .retain(|anchor| anchor.kv.prompt_len() <= cursor);
        if self
            .pending
            .as_ref()
            .is_some_and(|anchor| anchor.kv.prompt_len() > cursor)
        {
            self.pending = None;
        }
        self.passed.retain(|anchor| anchor.kv.prompt_len() <= cursor);
        let removed = before - (self.committed.len() + usize::from(self.pending.is_some()));
        ANCHOR_TELEMETRY
            .tombstoned_cursor
            .fetch_add(removed as u64, Ordering::Relaxed);
        self.changed();
    }

    pub fn ticket(&mut self, anchor_id: u64) -> Result<AnchorTicket> {
        if self.poisoned {
            return Err(AnchorRestoreRefusal::Poisoned.counted());
        }
        if self.transaction.is_some() {
            return Err(AnchorRestoreRefusal::Transaction.counted());
        }
        if self.anchor(anchor_id).is_none() {
            return Err(AnchorRestoreRefusal::Unavailable.counted());
        }
        let ticket = AnchorTicket {
            origin: self.origin,
            epoch: self.epoch,
            anchor_id,
            operation: self.next_operation,
        };
        self.transaction = Some((AnchorTransaction::Restore, ticket));
        self.next_operation = self.next_operation.checked_add(1).expect("Qwen anchor operation overflow");
        Ok(ticket)
    }

    pub fn validate_ticket(&self, ticket: AnchorTicket) -> Result<&Qwen35Anchor> {
        if self.poisoned {
            return Err(AnchorRestoreRefusal::Poisoned.counted());
        }
        if ticket.origin != self.origin || ticket.epoch != self.epoch
            || self.transaction != Some((AnchorTransaction::Restore, ticket)) {
            return Err(AnchorRestoreRefusal::Stale.counted());
        }
        self.anchor(ticket.anchor_id).ok_or_else(|| AnchorRestoreRefusal::Unavailable.counted())
    }

    pub fn before_restore(&mut self, ticket: AnchorTicket) -> Result<()> {
        anyhow::ensure!(self.transaction == Some((AnchorTransaction::Restore, ticket)),
            "Qwen anchor restore ticket is not open");
        self.validate_ticket(ticket)?;
        let rank = self
            .committed
            .iter()
            .rev()
            .position(|anchor| anchor.id == ticket.anchor_id)
            .expect("validated anchor rank");
        let depth = self
            .anchor(ticket.anchor_id)
            .expect("validated anchor")
            .kv
            .prompt_len();
        // C2 Phase B discards any unpublished request payload, including an
        // ancestor whose live rows happen not to overlap the ensuing writes.
        let pending = usize::from(self.pending.take().is_some());
        self.passed.clear();
        self.on_cursor_set(depth);
        if pending != 0 {
            ANCHOR_TELEMETRY.tombstoned_cursor.fetch_add(pending as u64, Ordering::Relaxed);
            self.changed();
        }
        self.went_back |= rank > 0;
        self.restore_rank = Some(rank);
        Ok(())
    }


    pub fn finish_restore(&mut self, ticket: AnchorTicket, success: bool) -> Result<usize> {
        anyhow::ensure!(self.transaction == Some((AnchorTransaction::Restore, ticket)),
            "stale Qwen anchor restore completion");
        let rank = self.restore_rank.take().ok_or_else(|| anyhow!("Qwen restore never entered Phase B"))?;
        self.transaction = None;
        if success {
            ANCHOR_TELEMETRY.restores_by_rank[rank].fetch_add(1, Ordering::Relaxed);
            self.changed();
        }
        Ok(rank)
    }
    pub fn poison_and_clear(&mut self) {
        self.committed.clear();
        self.passed.clear();
        self.pending = None;
        self.transaction = None;
        self.restore_rank = None;
        self.poisoned = true;
        self.changed();
    }

    pub fn reset(&mut self) {
        let removed = self.committed.len() + usize::from(self.pending.is_some());
        ANCHOR_TELEMETRY.tombstoned_cold_reset.fetch_add(removed as u64, Ordering::Relaxed);
        self.committed.clear();
        self.passed.clear();
        self.pending = None;
        self.went_back = false;
        self.poisoned = false;
        self.transaction = None;
        self.restore_rank = None;
        self.origin = next_origin();
        self.epoch = 0;
        self.publish_gauge();
    }

    pub fn committed_owned(&self) -> AnchorOwnedBytes {
        let mut owned = AnchorOwnedBytes::default();
        for (index, anchor) in self.committed.iter().enumerate() {
            owned.add(incremental_owned(anchor, &self.committed[..index]));
        }
        owned
    }

    pub fn pending_owned(&self) -> AnchorOwnedBytes {
        let mut owned = AnchorOwnedBytes::default();
        for anchor in self.passed.iter().chain(&self.pending) {
            owned.add(incremental_owned(anchor, &self.committed));
        }
        owned
    }

    pub fn owned_bytes(&self) -> usize {
        let committed = self.committed_owned().total();
        committed.saturating_add(self.pending_owned().total())
    }

    fn changed(&mut self) {
        self.epoch = self
            .epoch
            .checked_add(1)
            .expect("Qwen anchor store epoch overflow");
        self.publish_gauge();
    }

    fn publish_gauge(&self) {
        let mut gauges = ANCHOR_GAUGES
            .lock()
            .expect("Qwen anchor gauge lock poisoned");
        if gauges.len() <= self.metric_slot {
            gauges.resize_with(self.metric_slot + 1, Qwen35AnchorGauge::default);
        }
        gauges[self.metric_slot] = Qwen35AnchorGauge {
            slot: self.metric_slot,
            committed_count: self.committed.len(),
            committed: self.committed_owned(),
            pending: self.pending_owned(),
        };
    }
}

/// Admission and cancellation share the same atomic restore and failure path.
pub(in crate::serve::api) fn restore_committed_anchor(
    kv: &mut crate::inference::models::qwen35::kv_cache::HybridKvCache,
    slot: crate::serve::multi_seq_kv::SlotId,
    store: &mut Qwen35AnchorStore,
    anchor_id: u64,
    supervisor: &crate::serve::api::engine_supervisor::EngineSupervisor,
    mut draft: DraftRestore<'_>,
) -> Result<usize> {
    use anyhow::Context;
    let ticket = store.ticket(anchor_id)?;
    let mut mutating = false;
    let started = std::time::Instant::now();
    let result = (|| {
        let anchor = store.validate_ticket(ticket)?;
        let plan = kv.plan_slot_anchor_restore(slot, &anchor.kv)?;
        if anchor.draft_prefix.maintained() && (draft.is_none() || anchor.draft.is_none()) {
            return Err(AnchorRestoreRefusal::Validation.counted());
        }
        let draft_image = anchor.draft.clone();
        let lease = supervisor.arm(
            "Qwen35 anchor restore", super::QWEN35_WORKER_TRANSACTION_TIMEOUT,
        )?;
        let applied = (|| -> Result<()> {
            if let Some((_, runtime)) = draft.as_mut() {
                if let Some(image) = draft_image.as_ref() {
                    let anchor = store.validate_ticket(ticket)?;
                    runtime.prepare_lane_checkpoint_restore(
                        slot.0 as usize, image, &anchor.prompt_tokens)
                        .context(DFlash2CheckpointIncompatible("anchor token binding or geometry"))?;
                } else {
                    runtime.prepare_lane_checkpoint_change(slot.0 as usize)
                        .context(DFlash2CheckpointIncompatible("target-only anchor draft preparation"))?;
                }
            }
            store.before_restore(ticket)?;
            mutating = true;
            kv.apply_slot_anchor_restore(plan)?;
            if let (Some((device, runtime)), Some(image)) =
                (draft.as_mut(), draft_image.as_ref()) {
                runtime.restore_lane_checkpoint(device, slot.0 as usize, image)?;
            }
            if draft_image.is_none() {
                if let Some((_, runtime)) = draft.as_mut() {
                    runtime.clear_lane(slot.0 as usize)?;
                }
            }
            Ok(())
        })();
        let completed = lease.finish();
        // Do not mask the typed GPU failure with a watchdog completion error.
        applied.context("apply Qwen anchor restore")?;
        completed?;
        let rank = store.finish_restore(ticket, true)?;
        Ok(rank)
    })();
    record_anchor_restore(started.elapsed());
    if result.is_err() {
        if store.open_transaction().is_some() {
            store.abort_transaction(ticket)?;
        }
        record_anchor_restore_refused();
        if mutating {
            store.poison_and_clear();
            if let Some((_, runtime)) = draft.as_mut() {
                // A failed pair is never offered as a usable target or draft.
                if let Err(error) = runtime.clear_lane(slot.0 as usize) {
                    supervisor.poison_now("qwen-paired-draft-invalidation");
                    tracing::error!(slot = slot.0, error = %error,
                        "Qwen paired restore could not invalidate the draft lane");
                }
            }
        }
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve::api) enum AnchorRecovery {
    Preserved { tokens: usize },
    Restored { rank: usize, tokens: usize },
    Reset,
}

/// The owning cancellation state transition, also used by real-artifact tests.
pub(in crate::serve::api) fn recover_cancelled_prefix(
    kv: &mut crate::inference::models::qwen35::kv_cache::HybridKvCache,
    slot: crate::serve::multi_seq_kv::SlotId,
    request: u64,
    store: &mut Qwen35AnchorStore,
    tokens: &mut Vec<u32>,
    spec: &mut Option<Qwen35SpecPrefixBoundary>,
    preserve: bool,
    supervisor: &crate::serve::api::engine_supervisor::EngineSupervisor,
    mut draft: DraftRestore<'_>,
    draft_prefix: &mut Qwen35DraftPrefix,
) -> Result<AnchorRecovery> {
    use anyhow::Context;
    store.discard_pending(request);
    let live = kv.sequence_len_for_slot(slot)? as usize;
    let graft = kv.graft_region_for_slot(slot)? as usize;
    let physical_tokens = graft.checked_add(tokens.len()).context("Qwen recovery cursor overflow")?;
    if preserve && !tokens.is_empty() && live == physical_tokens {
        if draft_prefix.maintained() {
            let (_, runtime) = draft.as_mut()
                .ok_or_else(|| DFlash2CheckpointIncompatible("maintained live prefix has no runtime"))?;
            if !runtime.align_lane_prefix(slot.0 as usize, tokens) {
                return Err(DFlash2CheckpointIncompatible("cancelled live-prefix binding").into());
            }
        }
        kv.validate_sequence_len_for_slot(slot, physical_tokens)?;
        if spec.as_ref().is_some_and(|boundary| boundary.token_count != tokens.len()
            || kv.validate_speculative_cursors_for_slot(slot, physical_tokens).is_err()) {
            *spec = None;
        }
        return Ok(AnchorRecovery::Preserved { tokens: tokens.len() });
    }
    if let Some(id) = store.committed().iter().rev()
        .find(|anchor| anchor.kv.prompt_len() <= live && !anchor.prompt_tokens.is_empty())
        .map(|anchor| anchor.id)
    {
        match restore_committed_anchor(kv, slot, store, id, supervisor, draft.as_mut()
            .map(|(device, runtime)| (*device, &mut **runtime))) {
            Ok(rank) => {
                let anchor = store.anchor(id).expect("successful restore retains selected anchor");
                tokens.clone_from(&anchor.prompt_tokens);
                *draft_prefix = anchor.draft_prefix;
                *spec = anchor.spec.clone().filter(|boundary|
                    boundary.token_count == tokens.len()
                    && kv.validate_speculative_cursors_for_slot(slot, anchor.kv.prompt_len()).is_ok());
                return Ok(AnchorRecovery::Restored { rank, tokens: tokens.len() });
            }
            Err(error) if !supervisor.is_healthy()
                || crate::serve::api::engine::is_fatal_command_buffer_error(&error) => {
                return Err(error.context("Qwen cancellation checkpoint restore"));
            }
            Err(error) => return Err(error.context("Qwen cancellation paired checkpoint restore")),
        }
    }
    kv.reset_for_slot(slot).context("reset Qwen slot after cancellation")?;
    if let Some((_, runtime)) = draft.as_mut() {
        runtime.clear_lane(slot.0 as usize)?;
    }
    tokens.clear();
    *spec = None;
    *draft_prefix = Qwen35DraftPrefix::default();
    store.reset();
    Ok(AnchorRecovery::Reset)
}

/// The operator's depth; without one it follows from this Mac's memory.
pub(in crate::serve::api) fn configured_anchor_depth() -> Result<Option<usize>> {
    match std::env::var("HF2Q_QWEN_ANCHOR_DEPTH") {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|_| anyhow!("HF2Q_QWEN_ANCHOR_DEPTH must be an integer in 1..=8"))
            .and_then(|depth| {
                if (1..=8).contains(&depth) {
                    Ok(Some(depth))
                } else {
                    Err(anyhow!(
                        "HF2Q_QWEN_ANCHOR_DEPTH must be in 1..=8 (got {depth})"
                    ))
                }
            }),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(anyhow!("read HF2Q_QWEN_ANCHOR_DEPTH: {error}")),
    }
}

pub(in crate::serve::api) fn configured_anchor_quota() -> Result<Option<usize>> {
    match std::env::var("HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX") {
        Ok(value) => {
            let bytes = value.parse::<usize>().map_err(|_| {
                anyhow!("HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX must be a positive integer")
            })?;
            if bytes == 0 {
                Err(anyhow!(
                    "HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX must be greater than zero"
                ))
            } else {
                Ok(Some(bytes))
            }
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(anyhow!("read HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX: {error}")),
    }
}

fn next_origin() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut current = NEXT.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .expect("Qwen anchor store origin overflow");
        match NEXT.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return current,
            Err(observed) => current = observed,
        }
    }
}
