//! V4.1 owns compressed state by producer, not by consumer layer. A rollback
//! copies only overwrite-backed sections. Later append-only rows stay hidden
//! behind the restored cursor, including a just-completed ratio-two group.

pub mod arena;
pub mod identity;
mod image;
pub mod prefix;
pub mod storage;

use std::sync::{Arc, Weak};

use anyhow::{ensure, Context, Result};
use mlx_native::{MlxBuffer, MlxDevice};

use super::Deepseek4Config;
use crate::inference::models::deepseek4::{
    engram::hash::{EngramHashConfig, EngramHashState},
    Deepseek4Variant,
};
use identity::CacheIdentity;
use storage::{points::Point, Plan, Storage};

/// The decoder can trail committed global rows only under the CED contract.
/// A draft window advances from target inputs, not from speculative guesses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Progress {
    pub decoder: usize,
    pub draft: usize,
}

impl Progress {
    fn validate(self, position: usize, identity: &CacheIdentity) -> Result<()> {
        ensure!(
            self.decoder <= position && (identity.is_approximate() || self.decoder == position),
            "invalid V4.1 decoder cursor"
        );
        ensure!(
            self.draft <= position && (identity.has_draft() || self.draft == 0),
            "invalid V4.1 draft cursor"
        );
        Ok(())
    }
}

pub struct Cache {
    storage: Storage,
    identity: CacheIdentity,
    fingerprint: [u8; 32],
    config: Arc<Deepseek4Config>,
    tokens: Vec<u32>,
    images: Vec<bool>,
    history: EngramHashState,
    progress: Progress,
    poisoned: bool,
    // A rewind revokes descendants even if a new branch reaches the same
    // position. A matching model fingerprint alone cannot prove ancestry.
    anchors: Vec<Weak<()>>,
    // In position order, and never past the ledger.
    points: Vec<Point>,
    /// A point inside the short append that is running.
    passing: Option<storage::points::Passing>,
    point_limit: usize,
    /// How deep the points of an opening reach.
    opening: usize,
}

/// All fallible host work precedes the first GPU write. A cohort prepares
/// every member before encoding, then publishes all members after one fence.
pub(crate) struct PendingAppend<'a> {
    cache: &'a mut Cache,
    tokens: &'a [u32],
    text_mask: Option<&'a [bool]>,
    history: EngramHashState,
    progress: Progress,
}

// A partially written image cannot be sampled or used as a prompt anchor.
// Dropping this record on cancellation deliberately leaves the cache poisoned.
pub(crate) struct Suspended {
    history: EngramHashState,
    progress: Progress,
}

impl Suspended {
    pub(crate) fn resume<'a>(
        self,
        cache: &'a mut Cache,
        tokens: &'a [u32],
    ) -> Result<PendingAppend<'a>> {
        ensure!(
            cache.poisoned
                && cache.position() + tokens.len() == self.history.next_position() as usize,
            "wrong text span for parked append"
        );
        Ok(PendingAppend {
            cache,
            tokens,
            text_mask: None,
            history: self.history,
            progress: self.progress,
        })
    }
}

impl PendingAppend<'_> {
    pub(crate) fn park(self) -> Result<Suspended> {
        ensure!(
            self.text_mask.is_none() && self.cache.poisoned,
            "expected a started text append"
        );
        Ok(Suspended {
            history: self.history,
            progress: self.progress,
        })
    }

    pub(crate) fn storage(&mut self) -> &mut Storage {
        self.cache.poisoned = true;
        &mut self.cache.storage
    }

    /// This append ends at or passes a restore point.
    pub(crate) fn keeps_point(&self) -> bool {
        self.cache.passing.is_some() || !self.cache.storage.captures.is_empty()
    }

    /// Preview only the known text suffix. Neither the current append nor
    /// the successor publishes its hash history at this point.
    pub(crate) fn preview_text(&self, tokens: &[u32], rows: &mut [u64]) -> Result<()> {
        let mut history = self.history.clone();
        let start = history.next_position();
        hash_config(&self.cache.config)?.hash_chunk(&mut history, start, tokens, None, rows)?;
        Ok(())
    }

    pub(crate) fn commit(self) {
        let cache = self.cache;
        cache.tokens.extend_from_slice(self.tokens);
        match self.text_mask {
            Some(mask) => cache.images.extend(mask.iter().map(|text| !text)),
            None => cache.images.resize(cache.tokens.len(), false),
        }
        cache.history = self.history;
        cache.progress = self.progress;
        cache.poisoned = false;
        cache.publish_points();
    }
}

/// Unpooled projections owned until acceptance, in producer order.
pub(crate) type VerifiedPools = Vec<(usize, [MlxBuffer; 2])>;

/// A single-use undo record for one verification call. Never expose its
/// reduced image as a reusable prefix, recovery point or encoder cut.
pub(crate) struct VerifyAnchor {
    saved: Snapshot,
}

impl VerifyAnchor {
    pub(crate) fn settle(
        self,
        cache: &mut Cache,
        keep: Option<usize>,
        rows: usize,
        pools: VerifiedPools,
    ) -> Result<()> {
        match keep {
            None => cache.restore(&self.saved),
            Some(n) if n < rows => cache.retain_verified(&self.saved, n, pools),
            _ => Ok(()),
        }
    }
}

pub struct Snapshot {
    key: Arc<()>,
    overwrite: Vec<u8>,
    // Only populated inside a single-use VerifyAnchor.
    verify_rows: Option<usize>,
    progress: Progress,
    position: usize,
    cut: Option<storage::cut::Cut>,
}

fn hash_config(config: &Deepseek4Config) -> Result<&EngramHashConfig> {
    match &config.variant {
        Deepseek4Variant::V41Flash1017(extra) => Ok(&extra.engram),
        Deepseek4Variant::V4Flash0731 => anyhow::bail!("0731 requires its own cache"),
    }
}

impl Cache {
    /// Table rows for the text that follows the committed tokens.
    pub(crate) fn preview_text(&self, tokens: &[u32], rows: &mut [u64]) -> Result<()> {
        let mut history = self.history.clone();
        let start = history.next_position();
        hash_config(&self.config)?.hash_chunk(&mut history, start, tokens, None, rows)?;
        Ok(())
    }

    pub(crate) fn identity(&self) -> CacheIdentity {
        self.identity
    }

    pub fn allocate(
        device: &MlxDevice,
        config: Arc<Deepseek4Config>,
        context: usize,
        identity: CacheIdentity,
    ) -> Result<Self> {
        let fingerprint = identity.fingerprint(&config)?;
        let history = hash_config(&config)?.new_sequence();
        let storage = Storage::allocate(device, &config, context, identity.has_draft())?;
        Ok(Self {
            storage,
            identity,
            fingerprint,
            config,
            history,
            tokens: Vec::new(),
            images: Vec::new(),
            progress: Progress {
                decoder: 0,
                draft: 0,
            },
            poisoned: false,
            anchors: Vec::new(),
            points: Vec::new(),
            passing: None,
            point_limit: 0,
            opening: 0,
        })
    }

    pub fn plan(&self) -> &Plan {
        self.storage.plan()
    }

    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    pub fn progress(&self) -> Progress {
        self.progress
    }

    pub(crate) fn draft_views(&self) -> Result<[MlxBuffer; 3]> {
        ensure!(!self.poisoned, "cannot access a poisoned draft window");
        let view = |stage| -> Result<MlxBuffer> {
            Ok(self
                .storage
                .draft_window(stage)?
                .slice_view(0, 128 * 512)
                .with_shape(vec![1, 128, 512])?)
        };
        Ok([view(0)?, view(1)?, view(2)?])
    }

    pub(crate) fn publish_draft(&mut self, end: usize) -> Result<()> {
        ensure!(
            !self.poisoned
                && self.identity.has_draft()
                && end == self.position()
                && end >= self.progress.draft,
            "invalid Flash-1017 draft publication"
        );
        self.progress.draft = end;
        Ok(())
    }

    pub(crate) fn preview_seed(&self, token: u32, rows: &mut [u64]) -> Result<()> {
        ensure!(!self.poisoned, "V4.1 cache requires rollback");
        let mut history = self.history.clone();
        let start = history.next_position();
        hash_config(&self.config)?.hash_chunk(&mut history, start, &[token], None, rows)?;
        Ok(())
    }

    pub(crate) fn committed_tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn mapped_history(&self) -> &[i32] {
        self.history.mapped_history()
    }

    pub fn matches_prefix(&self, fingerprint: &[u8; 32], tokens: &[u32], images: &[bool]) -> bool {
        !self.poisoned
            && fingerprint == &self.fingerprint
            && tokens.len() == images.len()
            && tokens.starts_with(&self.tokens)
            && images.starts_with(&self.images)
    }

    /// Publish a contiguous group only after the caller has completed its
    /// writes. A failed submission may have touched a window: the caller must
    /// restore a prior snapshot or discard this cache, never reuse it as-is.
    /// The mask is true for text, matching the native hash and gate APIs.
    pub fn append(
        &mut self,
        tokens: &[u32],
        text_mask: Option<&[bool]>,
        progress: Progress,
        hash_rows: &mut [u64],
        write: impl FnOnce(&mut Storage, usize, &[u64]) -> Result<()>,
    ) -> Result<()> {
        let start = self.position();
        let mut append = self.prepare_append(tokens, text_mask, progress, hash_rows)?;
        write(append.storage(), start, hash_rows)?;
        append.commit();
        Ok(())
    }

    pub(crate) fn prepare_append<'a>(
        &'a mut self,
        tokens: &'a [u32],
        text_mask: Option<&'a [bool]>,
        progress: Progress,
        hash_rows: &mut [u64],
    ) -> Result<PendingAppend<'a>> {
        ensure!(!self.poisoned, "V4.1 cache requires rollback");
        let start = self.position();
        let end = start
            .checked_add(tokens.len())
            .context("V4.1 position overflow")?;
        ensure!(
            end > start && end <= self.plan().context(),
            "invalid V4.1 append extent"
        );
        progress.validate(end, &self.identity)?;
        ensure!(
            progress.decoder >= self.progress.decoder && progress.draft >= self.progress.draft,
            "V4.1 append regresses a cursor"
        );
        let mut history = self.history.clone();
        hash_config(&self.config)?.hash_chunk(
            &mut history,
            start as u64,
            tokens,
            text_mask,
            hash_rows,
        )?;
        self.tokens.try_reserve(tokens.len())?;
        self.images.try_reserve(tokens.len())?;
        // Like a long prompt, a part with a picture keeps no point.
        self.prepare_passing(if text_mask.is_none() { tokens.len() } else { 0 });
        Ok(PendingAppend {
            cache: self,
            tokens,
            text_mask,
            history,
            progress,
        })
    }

    /// Its contents are unknown: only a rollback may use it again.
    pub(crate) fn poison(&mut self) {
        self.poisoned = true;
    }

    pub(crate) fn verify_anchor(&mut self, rows: usize) -> Result<VerifyAnchor> {
        let compact = (1..=6).contains(&rows)
            && self.progress.decoder == self.position()
            && self.progress.draft == self.position()
            && self.identity.has_draft();
        Ok(VerifyAnchor {
            saved: self.save(compact.then_some(rows))?,
        })
    }

    pub fn snapshot(&mut self) -> Result<Snapshot> {
        self.save(None)
    }

    fn save(&mut self, verify_rows: Option<usize>) -> Result<Snapshot> {
        ensure!(!self.poisoned, "cannot snapshot a poisoned V4.1 cache");
        let position = self.position();
        let mut total = 0usize;
        let ranges = |kind: storage::Section, len| kind.backup_ranges(position, len, verify_rows);
        self.plan().sections(position, false, |kind, size| {
            let size = ranges(kind, size).into_iter().map(|r| r.len()).sum();
            total = total.checked_add(size).context("snapshot overflow")?;
            Ok(())
        })?;
        let mut overwrite = Vec::new();
        overwrite.try_reserve_exact(total)?;
        self.storage.sections(position, false, |kind, data| {
            for range in ranges(kind, data.len()) {
                overwrite.extend_from_slice(&data[range]);
            }
            Ok(())
        })?;
        let key = Arc::new(());
        self.anchors.retain(|anchor| anchor.strong_count() > 0);
        self.anchors.push(Arc::downgrade(&key));
        Ok(Snapshot {
            key,
            overwrite,
            verify_rows,
            position,
            progress: self.progress,
            cut: None,
        })
    }

    fn anchor_index(&self, anchor: &Snapshot) -> Result<usize> {
        let key = Arc::downgrade(&anchor.key);
        self.anchors
            .iter()
            .position(|w| w.ptr_eq(&key))
            .context("foreign or superseded V4.1 snapshot")
    }

    fn restore_history(&mut self) -> Result<()> {
        self.history = hash_config(&self.config)?.restore_sequence(&self.tokens, &self.images)?;
        Ok(())
    }

    /// Keep the actual verification prefix. Re-running fewer rows can change
    /// BF16 reductions, so even the accepted keys would no longer be the ones
    /// used to draw these tokens. Draft windows have not been published yet.
    pub(crate) fn retain_verified(
        &mut self,
        anchor: &Snapshot,
        keep: usize,
        pools: VerifiedPools,
    ) -> Result<()> {
        use storage::Section;
        let index = self.anchor_index(anchor)?;
        let start = anchor.position;
        let rows = self
            .position()
            .checked_sub(start)
            .context("invalid verification anchor")?;
        ensure!(
            !self.poisoned
                && (1..rows).contains(&keep)
                && rows <= 128
                && anchor.verify_rows.is_none_or(|n| n == rows)
                && self.progress.decoder == self.position()
                && self.progress.draft == start
                && anchor.progress.decoder == start
                && anchor.progress.draft == start,
            "invalid verification prefix"
        );
        let end = start + keep;
        let mut bytes = anchor.overwrite.as_slice();
        let mut pending = pools.into_iter().flat_map(|(layer, [kv, gate])| {
            [
                (Section::PendingKv(layer), kv),
                (Section::PendingScore(layer), gate),
            ]
        });
        self.poisoned = true;
        self.storage.sections_mut(start, false, |kind, dst| {
            let size = kind
                .backup_ranges(start, dst.len(), anchor.verify_rows)
                .into_iter()
                .map(|r| r.len())
                .sum();
            let (saved, rest) = bytes.split_at(size);
            bytes = rest;
            match kind {
                Section::Window(_) => {
                    // At most one wrap, so no rejected row aliases an accepted one.
                    let stride = dst.len() / 128;
                    for pos in end..start + rows {
                        let offset = (pos % 128) * stride;
                        let src = if anchor.verify_rows.is_some() {
                            (pos - start) * stride
                        } else {
                            offset
                        };
                        dst[offset..offset + stride].copy_from_slice(&saved[src..src + stride]);
                    }
                }
                Section::PendingKv(_) | Section::PendingScore(_) => {
                    let (expected, projection) =
                        pending.next().context("missing verification pool")?;
                    ensure!(expected == kind, "misordered verification pool");
                    let values: &[u8] = bytemuck::cast_slice(projection.as_logical_slice::<f32>()?);
                    let stride = dst.len() / 2;
                    ensure!(
                        values.len() == rows * stride,
                        "wrong verification pool width"
                    );
                    // Each parity slot contains the most recent row of that parity.
                    if keep == 1 {
                        dst.copy_from_slice(saved);
                    }
                    for i in keep.saturating_sub(2)..keep {
                        let offset = ((start + i) % 2) * stride;
                        dst[offset..offset + stride]
                            .copy_from_slice(&values[i * stride..(i + 1) * stride]);
                    }
                }
                Section::DraftWindow(_) => {}
                Section::Compressed(_) | Section::Index(_) => unreachable!(),
            }
            Ok(())
        })?;
        ensure!(pending.next().is_none(), "unexpected verification pool");
        self.tokens.truncate(end);
        self.images.truncate(end);
        self.restore_history()?;
        self.points.retain(|p| p.position <= end);
        self.progress.decoder = end;
        self.anchors.truncate(index + 1);
        self.poisoned = false;
        Ok(())
    }

    pub fn restore(&mut self, anchor: &Snapshot) -> Result<()> {
        if let Some(rows) = anchor.verify_rows {
            ensure!(
                self.position() == anchor.position + rows && self.progress.draft == anchor.position,
                "invalid verification rollback"
            );
        }
        let index = self.anchor_index(anchor)?;
        self.poisoned = true;
        let mut bytes = anchor.overwrite.as_slice();
        self.storage
            .sections_mut(anchor.position, false, |kind, dst| {
                for range in kind.backup_ranges(anchor.position, dst.len(), anchor.verify_rows) {
                    let (src, tail) = bytes.split_at(range.len());
                    dst[range].copy_from_slice(src);
                    bytes = tail;
                }
                Ok(())
            })?;
        self.tokens.truncate(anchor.position);
        self.images.truncate(anchor.position);
        self.restore_history()?;
        self.progress = anchor.progress;
        self.anchors.truncate(index + 1);
        self.points.retain(|p| p.position <= anchor.position);
        self.storage.captures.clear();
        self.poisoned = false;
        Ok(())
    }

    /// Transactional growth: preserve live anchors and replace the backing
    /// only after every visible section has migrated successfully.
    pub fn grow(&mut self, device: &MlxDevice, context: usize) -> Result<()> {
        ensure!(
            !self.poisoned && context >= self.plan().context(),
            "invalid V4.1 growth"
        );
        if context == self.plan().context() {
            return Ok(());
        }
        let draft = self.identity.has_draft();
        let target = Plan::new(&self.config, context, draft)?;
        let position = self.position();
        ensure!(
            self.plan().prefix_compatible(&target, position),
            "incompatible cache plans"
        );
        let mut storage = Storage::allocate(device, &self.config, context, draft)?;
        storage.sections_mut(position, true, |kind, dst| {
            dst.copy_from_slice(self.storage.section(kind, position)?);
            Ok(())
        })?;
        self.storage = storage;
        Ok(())
    }
}
