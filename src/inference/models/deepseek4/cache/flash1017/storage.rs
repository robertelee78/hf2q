//! Owned V4.1 KV roots. A source group's attention slab is laid out as
//! `[window_0, ..., window_n, compressed]`. Sparse attention receives the
//! entire slab and physical row indices, never an aliased writable view.

pub(crate) mod cut;
pub(crate) mod points;

use std::ops::Range;

use anyhow::{bail, ensure, Context, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};

use crate::inference::models::deepseek4::layer_plan::{Compressor1017, LayerPlan, Source};
use crate::inference::models::deepseek4::{Deepseek4Config, Deepseek4Variant};

const WINDOW: usize = 128;
const HEAD: usize = 512;
const INDEX: usize = 128;
const STAGES: usize = 3;
const ROW_BYTES: usize = HEAD * 2;
const WINDOW_BYTES: usize = WINDOW * ROW_BYTES;
const POOL_BYTES: usize = 2 * HEAD * 4;

/// IDs are backbone layer numbers (KV producers for shared sections), or
/// zero-based DSpark stage numbers. They never depend on allocation order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Section {
    Window(usize),
    Compressed(usize),
    Index(usize),
    PendingKv(usize),
    PendingScore(usize),
    DraftWindow(usize),
}

impl Section {
    // A tentative target block writes at most one turn of the ring. Pack
    // its undo rows in token order, even when they straddle the wrap.
    pub(super) fn backup_ranges(
        self,
        position: usize,
        bytes: usize,
        verify_rows: Option<usize>,
    ) -> [Range<usize>; 2] {
        match (self, verify_rows) {
            (Self::Window(_), Some(rows)) => {
                debug_assert!(rows <= WINDOW);
                let first = position % WINDOW;
                let tail = rows.min(WINDOW - first);
                [
                    first * ROW_BYTES..(first + tail) * ROW_BYTES,
                    0..(rows - tail) * ROW_BYTES,
                ]
            }
            // Draft rows publish only after settlement. Keep both small
            // parity pools, since two adjacent inputs can overwrite both.
            (Self::DraftWindow(_), Some(_)) => [0..0, 0..0],
            (Self::Compressed(_) | Self::Index(_), _) => unreachable!("append-only section"),
            _ => [0..bytes, 0..0],
        }
    }

    pub fn append_only(self) -> bool {
        matches!(self, Self::Compressed(_) | Self::Index(_))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Root {
    Attention(usize),
    Index(usize),
    Pool,
}

impl Root {
    fn bytes(self) -> usize {
        match self {
            Self::Attention(rows) => rows * ROW_BYTES,
            Self::Index(rows) => rows * INDEX * 2,
            Self::Pool => POOL_BYTES,
        }
    }

    fn allocate(self, device: &MlxDevice) -> Result<MlxBuffer> {
        let (dtype, shape) = match self {
            Self::Attention(rows) => (DType::BF16, vec![1, rows, HEAD]),
            Self::Index(rows) => (DType::BF16, vec![rows, INDEX]),
            Self::Pool => (DType::F32, vec![2, HEAD]),
        };
        // alloc_buffer explicitly zeroes the entire root, including ring and
        // pool tails. No section ever points into overwrite-only storage.
        Ok(device.alloc_buffer(self.bytes(), dtype, shape)?)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Group {
    first: usize,
    windows: usize,
    compressor: Option<Compressor1017>,
    slab: usize,
    index: Option<usize>,
    pools: Option<[usize; 2]>,
}

impl Group {
    fn compressed_rows(&self, position: usize) -> usize {
        match self.compressor {
            None => 0,
            Some(Compressor1017::Gated) => position / 2,
            Some(Compressor1017::Projection) => position,
        }
    }

    fn window_offset(&self, layer: usize) -> usize {
        (layer - self.first) * WINDOW
    }

    fn compressed_offset(&self) -> usize {
        self.windows * WINDOW
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plan {
    context: usize,
    layers: Vec<(LayerPlan, usize)>, // route and group number
    groups: Vec<Group>,
    roots: Vec<Root>,
    draft: Option<[usize; STAGES]>,
    selection: [u32; 3],
    bytes: usize,
}

impl Plan {
    pub fn new(config: &Deepseek4Config, context: usize, draft: bool) -> Result<Self> {
        let Deepseek4Variant::V41Flash1017(extra) = &config.variant else {
            bail!("V4.1 cache requires a Flash1017 config");
        };
        ensure!(
            (1..=1_048_576).contains(&context)
                && context <= config.max_position_embeddings as usize,
            "invalid V4.1 cache context {context}"
        );
        // These bounds also keep all slab offsets in signed 32-bit row
        // space and every individual allocation below 2 GiB.
        ensure!(
            (1..=40).contains(&config.num_hidden_layers)
                && config.num_hidden_layers as usize == config.layer_plans.len()
                && config.num_key_value_heads == 1
                && config.sliding_window as usize == WINDOW
                && config.head_dim as usize == HEAD
                && config.index_head_dim as usize == INDEX,
            "invalid Flash1017 cache geometry"
        );
        let mut layers = Vec::with_capacity(config.layer_plans.len());
        let mut groups: Vec<Group> = Vec::new();
        let mut index_source = None;
        let mut candidate = None;
        for (layer, &route) in config.layer_plans.iter().enumerate() {
            let LayerPlan::Flash1017 { attention, .. } = route else {
                bail!("unexpected 0731 plan at V4.1 layer {layer}");
            };
            if let Some(a) = attention {
                if a.kv == Source::Produce {
                    ensure!(
                        a.index == Source::Produce && candidate.is_none(),
                        "invalid V4.1 KV producer at layer {layer}"
                    );
                }
                match a.index {
                    Source::Produce => index_source = Some(layer as u32),
                    Source::Reuse(id) => ensure!(
                        index_source == Some(id),
                        "invalid index reuse at layer {layer}"
                    ),
                }
                let expected = match a.compressor {
                    Compressor1017::Gated => None,
                    Compressor1017::Projection if a.kv == Source::Produce => {
                        ensure!(
                            layer > 0
                                && groups
                                    .last()
                                    .is_some_and(|g| g.compressor == Some(Compressor1017::Gated)),
                            "projection must follow a gated KV source"
                        );
                        candidate = Some(layer as u32);
                        Some(Source::Produce)
                    }
                    Compressor1017::Projection => candidate.map(Source::Reuse),
                };
                ensure!(
                    a.candidates == expected,
                    "invalid candidate plan at layer {layer}"
                );
            } else {
                ensure!(index_source.is_none(), "late window-only layer {layer}");
            }
            if let Some(Source::Reuse(id)) = attention.map(|a| a.kv) {
                let group = groups.last_mut().context("missing V4.1 KV source")?;
                ensure!(
                    group.first == id as usize
                        && group.compressor == attention.map(|a| a.compressor),
                    "invalid KV reuse at layer {layer}"
                );
                group.windows += 1;
            } else {
                groups.push(Group {
                    first: layer,
                    windows: 1,
                    compressor: attention.map(|a| a.compressor),
                    slab: groups.len(),
                    index: None,
                    pools: None,
                });
            }
            layers.push((route, groups.len() - 1));
        }
        ensure!(candidate.is_some(), "missing V4.1 candidate producer");

        let mut roots: Vec<_> = groups
            .iter()
            .map(|g| Root::Attention(g.compressed_offset() + g.compressed_rows(context)))
            .collect();
        let mut push = |root| {
            let id = roots.len();
            roots.push(root);
            id
        };
        for group in &mut groups {
            let rows = group.compressed_rows(context);
            // At context one a gated source has a pending pair, but not a
            // single completed row. Metal refuses zero-byte allocations.
            if rows > 0 {
                group.index = Some(push(Root::Index(rows)));
            }
            if group.compressor == Some(Compressor1017::Gated) {
                group.pools = Some([push(Root::Pool), push(Root::Pool)]);
            }
        }
        let draft = draft.then(|| std::array::from_fn(|_| push(Root::Attention(WINDOW))));
        let bytes = roots.iter().try_fold(0usize, |sum, root| {
            sum.checked_add(root.bytes())
                .context("V4.1 cache size overflow")
        })?;
        Ok(Self {
            context,
            layers,
            groups,
            roots,
            draft,
            selection: [
                config.index_top_k,
                extra.candidate_block_size,
                extra.candidate_top_k_blocks,
            ],
            bytes,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn draft(&self) -> bool {
        self.draft.is_some()
    }

    /// Logical resident Metal bytes, excluding transient forward scratch.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Layout compatibility only; model, artifact and numerical identity
    /// are checked by the cache owner. Growth may add previously empty roots.
    pub fn prefix_compatible(&self, other: &Plan, position: usize) -> bool {
        position <= self.context.min(other.context)
            && self.draft() == other.draft()
            && self.layers == other.layers
            && self.selection == other.selection
    }

    fn group(&self, layer: usize) -> Result<&Group> {
        let &(_, group) = self.layers.get(layer).context("invalid V4.1 layer")?;
        Ok(&self.groups[group])
    }

    fn draft_root(&self, stage: usize) -> Result<usize> {
        self.draft
            .as_ref()
            .and_then(|ids| ids.get(stage))
            .copied()
            .context("invalid V4.1 draft stage")
    }

    /// Stable image order, independent of capacity and Metal root indices.
    /// Rings and pools are always fully initialized; only the completed
    /// prefix of either append-only table is visible.
    pub fn sections(
        &self,
        position: usize,
        include_append_only: bool,
        mut visit: impl FnMut(Section, usize) -> Result<()>,
    ) -> Result<()> {
        ensure!(position <= self.context, "V4.1 prefix exceeds capacity");
        for layer in 0..self.layers.len() {
            visit(Section::Window(layer), WINDOW_BYTES)?;
        }
        for group in &self.groups {
            if include_append_only && group.compressor.is_some() {
                let rows = group.compressed_rows(position);
                visit(Section::Compressed(group.first), rows * ROW_BYTES)?;
                visit(Section::Index(group.first), rows * INDEX * 2)?;
            }
            if group.pools.is_some() {
                visit(Section::PendingKv(group.first), POOL_BYTES)?;
                visit(Section::PendingScore(group.first), POOL_BYTES)?;
            }
        }
        if self.draft() {
            for stage in 0..STAGES {
                visit(Section::DraftWindow(stage), WINDOW_BYTES)?;
            }
        }
        Ok(())
    }

    fn location(&self, kind: Section, position: usize) -> Result<(Option<usize>, Range<usize>)> {
        ensure!(position <= self.context, "V4.1 prefix exceeds capacity");
        let layer = match kind {
            Section::Window(layer) => {
                let group = self.group(layer)?;
                let start = group.window_offset(layer) * ROW_BYTES;
                return Ok((Some(group.slab), start..start + WINDOW_BYTES));
            }
            Section::DraftWindow(stage) => {
                return Ok((Some(self.draft_root(stage)?), 0..WINDOW_BYTES))
            }
            Section::Compressed(id)
            | Section::Index(id)
            | Section::PendingKv(id)
            | Section::PendingScore(id) => id,
        };
        let group = self.group(layer)?;
        ensure!(
            group.first == layer && group.compressor.is_some(),
            "not a V4.1 KV source: {layer}"
        );
        let rows = group.compressed_rows(position);
        match kind {
            Section::Compressed(_) => {
                let start = group.compressed_offset() * ROW_BYTES;
                Ok((Some(group.slab), start..start + rows * ROW_BYTES))
            }
            Section::Index(_) => Ok((group.index, 0..rows * INDEX * 2)),
            Section::PendingKv(_) | Section::PendingScore(_) => {
                let pools = group.pools.context("not a gated V4.1 source")?;
                let score = matches!(kind, Section::PendingScore(_));
                Ok((Some(pools[usize::from(score)]), 0..POOL_BYTES))
            }
            Section::Window(_) | Section::DraftWindow(_) => unreachable!(),
        }
    }
}

/// Borrowed kernel inputs. Offsets count physical rows in `attention_kv`,
/// not bytes. Apply them only to nonnegative indices; keep masked -1 slots.
/// Index keys are shared even by layers publishing fresh top-k selections.
pub struct LayerBuffers<'a> {
    pub attention_kv: &'a MlxBuffer,
    pub window_offset: usize,
    pub compressed_offset: Option<usize>,
    pub compressed_rows: usize,
    pub index: Option<&'a MlxBuffer>,
    /// Only exposed to the producer, in KV, score order.
    pub pending: Option<[&'a MlxBuffer; 2]>,
    pub(crate) cut: Option<&'a cut::Cut>,
    pub(crate) captures: &'a [points::Capture],
}

/// Owns every allocation exactly once. As with mlx-native CPU access,
/// settle GPU work and release native aliases before visiting host sections.
pub struct Storage {
    plan: Plan,
    roots: Vec<MlxBuffer>,
    pub(super) cut: Option<cut::Cut>,
    pub(super) captures: Vec<points::Capture>,
    capture_split: usize,
}

impl Storage {
    pub fn allocate(
        device: &MlxDevice,
        config: &Deepseek4Config,
        context: usize,
        draft: bool,
    ) -> Result<Self> {
        let plan = Plan::new(config, context, draft)?;
        let roots = plan
            .roots
            .iter()
            .map(|root| root.allocate(device))
            .collect::<Result<_>>()?;
        Ok(Self { plan, roots, cut: None, captures: Vec::new(), capture_split: 0 })
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// `position` is the count of tokens including the current step.
    pub fn layer(&self, layer: usize, position: usize) -> Result<LayerBuffers<'_>> {
        ensure!(
            position <= self.plan.context,
            "V4.1 prefix exceeds capacity"
        );
        let g = self.plan.group(layer)?;
        let compressed_rows = g.compressed_rows(position);
        Ok(LayerBuffers {
            cut: self.cut.as_ref().filter(|c| layer < c.split && c.end == position),
            captures: if layer < self.capture_split { &self.captures } else { &[] },
            attention_kv: &self.roots[g.slab],
            window_offset: g.window_offset(layer),
            compressed_offset: (compressed_rows != 0).then(|| g.compressed_offset()),
            compressed_rows,
            index: g
                .index
                .filter(|_| compressed_rows != 0)
                .map(|id| &self.roots[id]),
            pending: g
                .pools
                .filter(|_| layer == g.first)
                .map(|pair| pair.map(|id| &self.roots[id])),
        })
    }

    pub fn draft_window(&self, stage: usize) -> Result<&MlxBuffer> {
        Ok(&self.roots[self.plan.draft_root(stage)?])
    }

    pub fn section(&self, kind: Section, position: usize) -> Result<&[u8]> {
        let (root, range) = self.plan.location(kind, position)?;
        let Some(id) = root else { return Ok(&[]) };
        let buffer = &self.roots[id];
        let bytes: &[u8] = match self.plan.roots[id] {
            Root::Pool => bytemuck::cast_slice(buffer.as_slice::<f32>()?),
            Root::Attention(_) | Root::Index(_) => bytemuck::cast_slice(buffer.as_slice::<u16>()?),
        };
        Ok(&bytes[range])
    }

    pub fn sections(
        &self,
        position: usize,
        include_append_only: bool,
        mut visit: impl FnMut(Section, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.plan
            .sections(position, include_append_only, |kind, _| {
                visit(kind, self.section(kind, position)?)
            })
    }

    /// Each callback borrows a subrange of one exclusively held, typed root.
    /// No MlxBuffer clones or slice views can escape through the visitor.
    pub fn sections_mut(
        &mut self,
        position: usize,
        include_append_only: bool,
        mut visit: impl FnMut(Section, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.plan
            .sections(position, include_append_only, |kind, _| {
                let (root, range) = self.plan.location(kind, position)?;
                let Some(id) = root else {
                    return visit(kind, &mut []);
                };
                let buffer = &mut self.roots[id];
                let bytes: &mut [u8] = match self.plan.roots[id] {
                    Root::Pool => bytemuck::cast_slice_mut(buffer.as_mut_slice::<f32>()?),
                    Root::Attention(_) | Root::Index(_) => {
                        bytemuck::cast_slice_mut(buffer.as_mut_slice::<u16>()?)
                    }
                };
                visit(kind, &mut bytes[range])
            })
    }
}

#[cfg(test)]
mod tests;
