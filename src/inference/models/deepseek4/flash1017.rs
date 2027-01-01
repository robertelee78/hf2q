//! Exact Flash-1017 graph. The verifier and executor are shared; each active
//! slot owns its cache, history and cross-layer arena.

mod ahead;
mod attention;
mod ced;
mod compact;
mod compressor;
mod draft;
mod draft_heads;
mod ffn;
mod gather;
pub(crate) mod graft;
mod hc;
 mod image;
pub(crate) mod imatrix;
 mod index;
mod joint;
pub(crate) use joint::{Flight, SpanRead, Spare, Spent, MIN_SLICE};
mod linear;
mod served;
pub(crate) mod steering;

use super::cache::flash1017::{
    arena::{Forward, ForwardArena},
    identity::*,
    storage::Storage,
    Cache, Progress, VerifiedPools,
};
use super::engram::{
    reader::{EngramPrefetch, EngramReader, EngramReaderConfig, ENGRAM_TABLE_NAME},
    MAX_ENGRAM_CHUNK_TOKENS,
};
use super::forward::EmbeddingArena;
use super::forward_support::{alloc, alloc_overwritten, alloc_persistent, reclaim_scratch, LayerScratch};
use super::layer_plan::LayerPlan;
use super::{Deepseek4Config, Deepseek4Model, Deepseek4Variant, Deepseek4Weights};
use crate::inference::glp::flash1017::{BoundPolicy, BoundStandard, Policy};
use crate::inference::glp::{BoundGlp, GlpHookPoint};
use crate::serve::gpu::GpuContext;
use crate::serve::startup_progress::{load_stage, LoadStage};
use anyhow::{ensure, Context, Result};
use attention::Rotary;
use ced::{Intent, Step};
use draft::GraphWeights;
pub use draft::{Draft, DraftBlock, MainTaps};
pub(crate) use draft::Forecast;
use gather::LayerRows;
use half::slice::HalfFloatSliceExt;
use image::ImageRows;
pub(crate) use image::ImageSpan;
use mlx_native::gguf::GgufFile;
use mlx_native::graph::GraphSession;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_activation_quant::DeepSeek41ActivationFormat;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxBufferPool, MlxDevice};
use served::Served;
use std::sync::Arc;

const SPAN: usize = 256;
/// Whether a decode tick sends its layers so far after this many. The host
/// encodes the next ones meanwhile, and the GPU must not run out before that.
fn decode_cut(layers: usize) -> bool {
    matches!(layers, 2 | 5 | 12 | 24)
}
/// macOS slows down a CPU that sleeps through a step. The work before the next
/// step then takes two to three times as long, and the GPU waits for it. So the
/// thread stays awake for the end of a step that writes text, at most this long.
/// Only on an M5 Ultra: on an M5 Max it gained nothing and costs power.
fn awake(device: &MlxDevice) -> std::time::Duration {
    static LIMIT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let ultra = device.name() == "Apple M5 Ultra";
        std::time::Duration::from_millis(if ultra { 60 } else { 0 })
    })
}

// The most rows one writing graph holds: a lane checks at most its pending
// token and five guesses, and lanes share a graph only up to this many rows.
// Larger cohorts split into several graphs. What a row computes must not
// depend on the others in its graph, or drafting changes the text.
const WRITING_ROWS: usize = mlx_native::ops::deepseek41_served_qmv::DEEPSEEK41_SERVED_WRITING_ROWS;
// The remaining short kernels state this width as a number.
const _: () = assert!(WRITING_ROWS == 6);
// Lanes with packed matrices and experts share a graph up to this many rows.
const JOINT_ROWS: usize = mlx_native::ops::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS;

/// One prompt or serial decode, one working set. A smaller final replay
/// can reuse the buffers of the settled text encoder.
pub(crate) struct PromptScratch<'a> {
    calibration: Option<steering::Hook<'a>>,
    pub(crate) scheduled_rows: usize,
    pub(crate) next: &'a [u32],
    primed: bool,
    primed_seed: bool,
    verification: Option<(&'a Draft, &'a mut Option<draft::Projected>)>,
    wide_lead: bool,
    rows: usize,
    embedding: Option<EmbeddingArena>,
    compact_ids: Option<MlxBuffer>,
    compact_state: Option<MlxBuffer>,
    pool: MlxBufferPool,
    /// Written tokens without a drafter: the step before may have started
    /// this one, and this one may start the next.
    turns: Option<ahead::Turns>,
    ahead: Option<ahead::Ahead>,
    led: Option<ahead::Prepared>,
}

impl Default for PromptScratch<'_> {
    fn default() -> Self {
        Self {
            calibration: None,
            scheduled_rows: 0,
            next: &[],
            primed: false,
            primed_seed: false,
            verification: None,
            wide_lead: false,
            rows: 0,
            embedding: None,
            compact_ids: None,
            compact_state: None,
            pool: MlxBufferPool::packed(),
            turns: None,
            ahead: None,
            led: None,
        }
    }
}

#[derive(Clone, Copy)]
enum HeadOutput {
    Owned,
    /// `leads` keeps what a lone agent's length rule needs from the scores.
    ProposalScratch { leads: bool },
}

enum Gather<'a> {
    Reading(EngramPrefetch<'a>),
    Staged(EngramPrefetch<'a>, &'a [u64], usize),
    Verifying(EngramPrefetch<'a>),
    Ready(&'a [half::bf16]),
    AfterFirst(&'a mut EngramReader, &'a [u64]),
}

#[derive(Default)]
pub struct Modifiers {
    pub(crate) glp: Option<Policy>,
    pub(crate) graft: Option<graft::Bank>,
    /// Keep quantized projections as stored, where expanding them does not fit.
    pub(crate) stored_dense: bool,
}

pub struct Flash1017 {
    /// Declared first: its command must end before the weights go.
    ahead: Option<ahead::Ahead>,
    turns: Option<ahead::Turns>,
    cfg: Arc<Deepseek4Config>,
    shape: DeepSeek41Shape,
    weights: Deepseek4Weights,
    /// For long prompt blocks on a host that keeps matrices as stored.
    restored: Option<Deepseek4Weights>,
    served: Option<Served>,
    ctx: GpuContext,
    reader: EngramReader,
    hashes: Vec<u64>,
    arena: ForwardArena,
    proposal_pool: Option<MlxBufferPool>,
    cache: Cache,
    extra_slots: Vec<joint::Slot>,
    encode_scratch: Option<joint::EncodeScratch>,
    /// Of the prompt read last, for the next one. A prompt that starts takes
    /// it, so this is never more than one parked span on top of the others.
    pub(super) spare: Option<Spare>,
    alone: (Option<EmbeddingArena>, MlxBufferPool),
    /// The buffers of rounds that check the guesses of several agents: of the
    /// first layer, then of each group. Getting new ones every time keeps the
    /// GPU waiting.
    checks: Vec<MlxBufferPool>,
    identity: CacheIdentity,
    glp: Option<BoundPolicy>,
    max_rows: usize,
    // Physical capacity before restricting joint work to its normal budget.
    solo_rows: usize,
    flash: bool,
    joins_rows: std::cell::OnceCell<bool>,
}

struct Encode<'a, 'g> {
    session: &'a mut GraphSession<'g>,
    registry: &'a mut KernelRegistry,
    device: &'a MlxDevice,
    cfg: &'a Deepseek4Config,
    weights: GraphWeights<'a>,
    /// The target's stored and restored weights, chosen anew for each lane.
    tables: Option<(&'a Deepseek4Weights, &'a Option<Deepseek4Weights>)>,
    served: Option<&'a Served>,
    split_router: bool,
    /// Several agents check more than [`WRITING_ROWS`] rows in this graph.
    joint: bool,
    floor: Option<usize>,
    shape: DeepSeek41Shape,
    start: usize,
    rows: usize,
    invalid: &'a MlxBuffer,
    rotary: &'a Rotary,
}

impl Flash1017 {
    /// The caller has authenticated the ordered shard set, its excluded table
    /// member, and reserved the requested context and scratch envelope.
    pub fn load(
        gguf: GgufFile,
        ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
        modifiers: Modifiers,
    ) -> Result<Self> {
        let gguf = gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME])?;
        Ok(Self::load_graph(gguf, ctx, identity, context, max_rows, modifiers)?.0)
    }

    pub(crate) fn load_dspark(
        gguf: GgufFile,
        companion: &GgufFile,
        busiest: bool,
        ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
        modifiers: Modifiers,
    ) -> Result<(Self, Draft)> {
        use super::dspark::{DsparkTargetWeights, DsparkWeights};
        let gguf = gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME])?;
        let (mut model, gguf) = Self::load_graph(gguf, ctx, identity, context, max_rows, modifiers)?;
        let device = model.ctx.device().clone();
        load_stage(LoadStage::CompanionLoad);
        let target = DsparkTargetWeights::from_resident(
            &gguf, &model.weights, device.clone(), model.served.is_none(),
        )?;
        ensure!(!busiest || model.served.is_some(), "a reduced drafter needs the served graph");
        let mut weights =
            DsparkWeights::load_from_gguf(companion, Arc::new(target), device, busiest)?;
        if model.served.is_some()
            && matches!(model.shape, DeepSeek41Shape::Main)
            && model.ctx.device().name() == "Apple M5 Ultra"
            && weights.storage() == super::dspark::DsparkStorage::Bf16
        {
            load_stage(LoadStage::CompanionPreparation);
            weights.pack_projections(model.ctx.split().1)?;
        }
        load_stage(LoadStage::CompanionPreparation);
        let draft = Draft::new(&model, Arc::new(weights))?;
        ensure!(
            draft.block_size() == 5 && max_rows >= 6,
            "DSpark requires five proposals and six verification rows"
        );
        Ok((model, draft))
    }

    fn load_graph(
        gguf: GgufFile,
        mut ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
        modifiers: Modifiers,
    ) -> Result<(Self, GgufFile)> {
        let Modifiers { glp, graft, stored_dense } = modifiers;
        ensure!(
            identity.graft_sha256 == graft.as_ref().map(graft::Bank::digest)
                && (graft.is_none() || identity.is_approximate()),
            "Flash-1214 graft and served cache identity disagree"
        );
        ensure!(
            identity.glp_sha256.as_ref() == glp.as_ref().map(Policy::cache_identity),
            "Flash-1017 GLP and cache identity disagree"
        );
        ensure!(
            identity.stored_dense == stored_dense,
            "Flash-1214 weight layout and cache identity disagree"
        );
        let served = identity.replay == ReplayPolicy::CedLastWindow;
        ensure!(
            if served {
                identity.attention == AttentionPrecision::F16
                    && identity.flash_attention
                    && identity.output_head == OutputHead::Q8Group64
            } else {
                identity.attention == AttentionPrecision::Bf16
                    && identity.output_head == OutputHead::AsLoaded
            } && match identity.draft {
                DraftPolicy::Disabled => true,
                DraftPolicy::Dspark {
                    exact_rows,
                    adaptive,
                    depth: 1..=5,
                    ..
                } => exact_rows != served && adaptive == served,
                _ => false,
            },
            "inconsistent Flash-1017 execution profile"
        );
        ensure!(
            (1..=MAX_ENGRAM_CHUNK_TOKENS.min(context)).contains(&max_rows),
            "invalid V4.1 query capacity"
        );
        let cfg = Arc::new(Deepseek4Config::from_gguf(&gguf)?);
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            anyhow::bail!("expected DeepSeek-V4.1")
        };
        let shape = [DeepSeek41Shape::Main, DeepSeek41Shape::SyntheticMain]
            .into_iter()
            .find(|s| {
                cfg.hidden_size as usize == s.hidden_dim()
                    && cfg.num_experts as usize == s.experts()
                    && cfg.expert_intermediate_size as usize == s.intermediate_dim()
                    && cfg.num_experts_per_tok as usize == s.top_k()
            })
            .context("unsupported V4.1 verifier geometry")?;
        let glp = glp
            .map(|policy| {
                load_stage(LoadStage::GlpBinding);
                ensure!(
                    cfg.hidden_size == 5120 && cfg.num_hidden_layers == 40,
                    "Flash-1017 GLP requires the full checkpoint geometry"
                );
                let report = policy.report();
                let alpha = policy.alpha();
                let bound = policy.bind(ctx.device())?;
                match &bound {
                    BoundPolicy::Native(native) => tracing::info!(
                        hook = native.vector.hook_point.as_str(),
                        mode = ?native.mode(),
                        alpha,
                        layers = ?native.vector.layers.keys(),
                        cache_identity = %hex::encode(identity.glp_sha256.expect("checked GLP key")),
                        "bound Flash-1017 GLP"
                    ),
                    BoundPolicy::Standard(_) => tracing::info!(
                        alpha,
                        policy = %report,
                        cache_identity = %hex::encode(identity.glp_sha256.expect("checked GLP key")),
                        "bound Flash-1214 standard GLP"
                    ),
                }
                Ok::<_, anyhow::Error>(bound)
            })
            .transpose()?;
        ensure!(
            cfg.num_attention_heads == 64
                && cfg.sliding_window == 128
                && cfg.rope_head_dim == 64
                && cfg.hyper_connection_sinkhorn_iterations == 20
                && cfg.hyper_connection_epsilon == 1e-6,
            "unsupported V4.1 attention or HC geometry"
        );
        let max_selected_rows = extra.engram.output_len(max_rows)?;
        let reader = EngramReader::new(
            &gguf,
            EngramReaderConfig {
                max_selected_rows,
                workers: max_selected_rows.min(EngramReaderConfig::FLASH1017_WORKERS),
                ..Default::default()
            },
        )?;
        let device = ctx.device();
        load_stage(LoadStage::CacheAllocation);
        let arena = ForwardArena::allocate(device, &cfg, max_rows, context)?;
        let cache = Cache::allocate(device, cfg.clone(), context, identity)?;
        let restores = stored_dense && served && matches!(shape, DeepSeek41Shape::Main);
        let (mut weights, gguf) =
            Deepseek4Weights::load_flash1017(gguf, &cfg, device.clone(), stored_dense, restores)?;
        load_stage(LoadStage::WeightPreparation);
        if served && matches!(shape, DeepSeek41Shape::Main) {
            weights.compact_served(cfg.layer_plans.len(), stored_dense)?;
        }
        let served = served
            .then(|| Served::load(&cfg, &weights, &mut ctx, graft, context))
            .transpose()?;
        if served.is_some() {
            weights.release_head();
        }
        let restored = restores
            .then(|| weights.restored(&gguf, cfg.layer_plans.len()))
            .transpose()?
            .flatten();
        let model = Self {
            ahead: None,
            turns: None,
            cfg,
            joins_rows: std::cell::OnceCell::new(),
            proposal_pool: (identity.has_draft() && served.is_some()).then(MlxBufferPool::new),
            served,
            shape,
            weights,
            restored,
            ctx,
            reader,
            hashes: vec![0; max_selected_rows],
            arena,
            cache,
            extra_slots: Vec::new(),
            encode_scratch: None,
            spare: None,
            alone: Default::default(),
            checks: Vec::new(),
            identity,
            glp,
            max_rows,
            solo_rows: max_rows,
            flash: identity.flash_attention,
        };
        Ok((model, gguf))
    }

    /// Load Engram rows into memory that is left over, in the background.
    pub(crate) fn load_table(&self) -> Result<()> {
        let Deepseek4Variant::V41Flash1017(extra) = &self.cfg.variant else {
            anyhow::bail!("missing V4.1 table geometry");
        };
        Ok(self.reader.fill(extra.engram.first_table_rows())?)
    }

    pub fn cache(&mut self) -> &mut Cache {
        self.settle_ahead();
        &mut self.cache
    }

    /// A single token uses the same layer loop and cache as a matrix append.
    /// Publish neither hashes nor cursors until all GPU work has completed.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<MlxBuffer> {
        self.forward_vision(tokens, &[], &mut PromptScratch::default())
    }

    pub(crate) fn forward_vision(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
        scratch: &mut PromptScratch<'static>,
    ) -> Result<MlxBuffer> {
        ensure!(!self.identity.has_draft(), "DSpark requires target capture");
        self.forward_inner(tokens, images, None, Step::All, None, scratch)?
            .context("missing target logits")
    }

    /// Retain the three attention inputs only when a drafter consumes them.
    pub fn forward_with_taps(&mut self, tokens: &[u32]) -> Result<(MlxBuffer, MainTaps)> {
        self.forward_vision_with_taps(tokens, &[])
    }

    pub(crate) fn forward_vision_with_taps(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
    ) -> Result<(MlxBuffer, MainTaps)> {
        let taps = MainTaps::allocate(self, tokens.len())?;
        let logits = self
            .forward_inner(
                tokens,
                images,
                Some(&taps),
                Step::All,
                None,
                &mut PromptScratch::default(),
            )?
            .context("missing verification logits")?;
        Ok((logits, taps))
    }

    pub(crate) fn prompt_chunk(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
        remaining: usize,
        draft: Option<&Draft>,
        scratch: &mut PromptScratch<'_>,
    ) -> Result<Option<MlxBuffer>> {
        ensure!(
            self.identity.has_draft() == draft.is_some(),
            "V4.1 prompt draft mismatch"
        );
        let step = Step::plan(
            &self.cache,
            self.served.is_some(),
            tokens.len(),
            Intent::Prompt { remaining },
            self.max_rows,
        )?;
        if scratch.rows != tokens.len() || step != Step::Encode || !images.is_empty() {
            scratch.embedding = None;
            scratch.compact_ids = None;
            scratch.compact_state = None;
        }
        let capture = remaining == 0 && images.is_empty();
        self.cache.prepare_cut(
            self.ctx.device(),
            tokens.len(),
            self.served.as_ref().filter(|_| capture).map(|s| s.split),
        )?;
        self.cache.prepare_points(
            self.ctx.device(),
            tokens.len(),
            self.served.as_ref().filter(|_| images.is_empty()).map(|s| s.split),
        );
        tracing::debug!(
            start = self.cache.position(),
            rows = tokens.len(),
            remaining,
            ?step,
            draft = draft.is_some(),
            "Flash-1017 prompt route"
        );
        let mut taps = None;
        let rows = if step == Step::Replay {
            ced::WINDOW
        } else {
            tokens.len()
        };
        if draft.is_some() && step != Step::Encode {
            taps = Some(MainTaps::for_suffix(self, tokens.len(), rows)?);
        }
        if scratch.rows != tokens.len() {
            // Only carry a settled, primed lead into its exact planned growth.
            // A supervisor split or a different route starts with an empty pool.
            let grow = scratch.wide_lead
                && scratch.primed
                && scratch.rows == 4096
                && tokens.len() == 8192
                && tokens.len() == scratch.scheduled_rows
                && step == Step::Encode
                && images.is_empty();
            let replay = step == Step::Replay
                && remaining == 0
                && tokens.len() >= 2048
                && tokens.len() < scratch.rows
                && self.served.is_some()
                && images.is_empty()
                && (draft.is_none() || mlx_native::tuned_m5(&self.ctx.device().name()))
                && self.glp.is_none()
                && scratch.calibration.is_none()
                && matches!(self.shape, DeepSeek41Shape::Main);
            if grow || replay {
                scratch.pool.carry_over()?;
            } else {
                scratch.pool.clear();
            }
            scratch.rows = tokens.len();
        }
        // Only GPU-written layer temporaries enter this pool. forward_inner
        // settles the submission before the next chunk can borrow it.
        // A supervisor may subdivide a scheduled chunk. Its first subspan
        // neither consumes the full gather nor precedes the planned successor.
        if tokens.len() != scratch.scheduled_rows {
            scratch.primed = false;
            scratch.next = &[];
        }
        // Replay consumes the full text gather before narrowing to its
        // decoder window. Only the producer needs to be an Encode step.
        if step != Step::Encode {
            scratch.next = &[];
        }
        // Encode does not capture draft taps. Reserve only for a second
        // full-width Encode, never for the Replay that seeds draft windows.
        scratch.wide_lead = tokens.len() == 4096
            && scratch.next.len() == 8192
            && remaining >= scratch.next.len() + ced::MIN_SPAN
            && self.cache.position() == 0;
        let logits = self.forward_inner(tokens, images, taps.as_ref(), step, None, scratch)?;
        if let (Some(draft), Some(taps)) = (draft, taps) {
            draft.capture(self, &taps, 0..rows)?;
        }
        Ok(logits)
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
        taps: Option<&MainTaps>,
        step: Step,
        verified: Option<&mut VerifiedPools>,
        scratch: &mut PromptScratch<'_>,
    ) -> Result<Option<MlxBuffer>> {
        let rows = tokens.len();
        let start = self.cache.position();
        ensure!(
            step != Step::All || self.cache.progress().decoder == start,
            "decode or verify on stale V4.1 decoder"
        );
        self.settle_ahead();
        let mut turns = scratch.turns.take();
        let mut ahead = scratch.ahead.take();
        let (mut pass, mut following) = match &mut turns {
            Some(turns) => {
                let [a, b] = &mut turns.arenas;
                let (now, next) = if turns.turn == 0 { (a, b) } else { (b, a) };
                let pass = match &mut ahead {
                    Some(ahead) => now.resume_forward(start, rows, std::mem::take(&mut ahead.cursor))?,
                    None => now.begin_forward(start, rows)?,
                };
                (pass, Some((next, &mut turns.spare)))
            }
            None => (self.arena.begin_forward(start, rows)?, None),
        };
        pass.verified = verified;
        let cfg = &self.cfg;
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        let (hashes, spare) = self.hashes.split_at_mut(extra.engram.output_len(rows)?);
        let (executor, registry) = self.ctx.split();
        let device = executor.device();
        let image = ImageRows::prepare(device, &self.weights, self.shape, &self.cache, tokens, images)?;
        let text_mask = image.as_ref().map(|input| &input.mask);
        let (rotary, invalid, led) = match ahead {
            Some(ahead) => {
                let old = scratch.embedding.replace(ahead.embedding);
                if let Some((_, spare)) = &mut following {
                    **spare = old;
                }
                (ahead.rotary, ahead.invalid, Some((ahead.next, ahead.command)))
            }
            None => (
                Rotary::for_forward(device, cfg, start, rows, self.served.is_some())?,
                device.alloc_buffer(4, DType::U32, vec![1])?,
                None,
            ),
        };
        let tail = step.tail(&rotary, rows)?;
        let context = self.cache.plan().context();
        let mut append = self.cache.prepare_append(
            tokens,
            image.as_ref().map(|input| input.text.as_slice()),
            Progress {
                decoder: step.decoder(&self.cache, start + rows),
                draft: self.cache.progress().draft,
            },
            hashes,
        )?;
        let keeps_point = append.keeps_point();
        let storage = append.storage();
        // Submit only work independent of the lookup. Sampling and
        // cache publication stay outside the submitted prefix.
        let overlap_first = self.served.is_some()
            && matches!(self.shape, DeepSeek41Shape::Main)
            && scratch.calibration.is_none()
            && text_mask.is_none()
            && super::submission::retained_reference_pipeline_enabled()
            && matches!(
                cfg.layer_plans.first(),
                Some(LayerPlan::Flash1017 {
                    engram_slot: None,
                    ..
                })
            );
        let overlap_decode = overlap_first
            && step == Step::All
            && (rows == 1 || (taps.is_some() && rows <= 6))
            && scratch.next.is_empty();
        // A warm continuation has no previous chunk to prime either table.
        // Use the same staged uploads as the wide lead, preserving draft taps.
        let suffix = start > 0
            && matches!(step, Step::Last | Step::Replay)
            && (32..2048).contains(&rows)
            && mlx_native::tuned_m5(&device.name());
        let stage = overlap_first
            && (suffix || (step == Step::Encode && rows >= 2048 && taps.is_none()))
            && spare.len() >= hashes.len();
        let staged_layer = match (stage, &self.served, extra.engram.layers()) {
            (true, Some(served), &[1, later]) if (2..served.split).contains(&(later as usize)) => {
                Some(later as usize)
            }
            _ => None,
        };
        let prefetch = if std::mem::take(&mut scratch.primed) {
            Gather::Ready(
                self.reader
                    .prepared_rows(hashes)
                    .context("Engram lookahead mismatch")?,
            )
        } else if scratch.primed_seed {
            let job = self
                .reader
                .prefetch_after_seed(hashes, extra.engram.output_len(1)?)?;
            if overlap_decode {
                Gather::Verifying(job)
            } else {
                Gather::Reading(job)
            }
        } else if overlap_decode && taps.is_some() {
            // Start the longer block read before encoding layer zero.
            // Plain decode still submits that layer before waking readers.
            Gather::Verifying(self.reader.prefetch_decode(hashes)?)
        } else if overlap_decode {
            Gather::AfterFirst(&mut self.reader, hashes)
        } else if let Some(later) = staged_layer {
            // Use the spare half of the hash arena for a layer-major permutation.
            // The next chunk recomputes its own hashes after both uploads.
            let cols = extra.engram.columns_per_layer();
            let (early, late) = spare[..hashes.len()].split_at_mut(rows * cols);
            for ((pair, a), b) in hashes
                .chunks_exact(cols * 2)
                .zip(early.chunks_exact_mut(cols))
                .zip(late.chunks_exact_mut(cols))
            {
                a.copy_from_slice(&pair[..cols]);
                b.copy_from_slice(&pair[cols..]);
            }
            Gather::Staged(self.reader.prefetch_lead(early)?, late, later)
        } else {
            Gather::Reading(self.reader.prefetch_flash1017(hashes, rows)?)
        };
        let mut session = executor
            .begin()
            .map(crate::inference::native_observation::session)?;
        let mut graph = Encode {
            session: &mut session,
            split_router: false,
            joint: false,
            tables: None,
            registry,
            device,
            cfg,
            weights: GraphWeights::Target(super::residency::for_rows(&self.weights, &self.restored, rows)),
            served: self.served.as_ref(),
            floor: None,
            shape: self.shape,
            start,
            rows,
            invalid: &invalid,
            rotary: &rotary,
        };
        let mut prefix = None;
        let mut first = Vec::new();
        let mut started = None;
        // A restore point copies the window as it is after this token.
        let following = following.filter(|_| {
            overlap_decode
                && taps.is_none()
                && start + 2 <= context
                && !keeps_point
                && matches!(
                    cfg.layer_plans.get(..2),
                    Some([
                        LayerPlan::Flash1017 { attention: None, .. },
                        LayerPlan::Flash1017 { attention: None, .. },
                    ])
                )
                && matches!(extra.engram.layers(), &[1, later] if later > 2)
        });
        let encoded = (|| {
            let led = match led {
                Some((next, command)) => {
                    first.extend(command.into_command());
                    let state = next.state.clone();
                    scratch.led = Some(next);
                    Some(state)
                }
                None => {
                    graph.prepare_phases(&rotary, start)?;
                    None
                }
            };
            // Plain committed tokens and text chunks overwrite every ID,
            // gathered row and residual after the previous submission drained.
            // Draft taps, validation status and logits never share this arena.
            let reuse = (step == Step::Encode && images.is_empty())
                || (overlap_decode && taps.is_none());
            // The wide text encoder consumes four identical BF16 streams.
            // Keep the F32 path for image fusion, tracing and decode.
            let direct = overlap_first
                && compact::compacts(&self.glp)
                && matches!(step, Step::Encode | Step::Replay)
                && rows >= 2048
                && mlx_native::tuned_m5(&device.name())
                && graph.weights.raw_matrix_ref("token_embd.weight")?.ggml_type
                    == mlx_native::GgmlType::BF16;
            let state = if let Some(state) = led {
                state
            } else if direct {
                graph.embed_compact(
                    tokens,
                    &mut scratch.compact_ids,
                    scratch.compact_state.take(),
                )?
            } else if reuse {
                let previous = scratch.embedding.take().filter(|a| a.ids.element_count() == rows);
                let arena = graph.embed_into(tokens, previous)?;
                let state = arena
                    .state
                    .slice_view(0, arena.state.element_count())
                    .with_shape(arena.state.shape().to_vec())?;
                scratch.embedding = Some(arena);
                state
            } else {
                graph.embed_target(tokens, image.as_ref())?
            };
            if overlap_decode && scratch.led.is_none() {
                // The GPU is idle until the first command arrives. Send the
                // embedding now and encode layer zero while it starts.
                first.extend(graph.submit_layer_prefix()?);
            }
            let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
            scratch.wide_lead = scratch.wide_lead
                && matches!(&prefetch, Gather::Staged(..))
                && mlx_native::tuned_m5(&device.name());
            let _lead = scratch
                .wide_lead
                .then(|| super::forward_support::WideLead::enter(4096, 8192));
            // Join the reader at the first layer that depends on its rows.
            let logits = graph.layers(
                storage,
                &mut pass,
                state,
                prefetch,
                &mut first,
                width,
                self.flash,
                self.glp
                    .as_ref()
                    .map(steering::Hook::from_policy)
                    .or(scratch.calibration),
                taps,
                text_mask,
                step,
                tail.as_ref(),
                scratch,
                &mut prefix,
            )?;
            // The target and its taps are complete in this command. No
            // window is visible until the draw and any rollback succeed.
            if overlap_decode {
                if let (Some(taps), Some((draft, dst))) = (taps, scratch.verification.take()) {
                    *dst = draft.project_verified(&mut graph, taps)?;
                }
            }
            if let (Some(following), Some(logits)) = (following, &logits) {
                first.extend(prefix.take());
                started = Some(graph.look_ahead(
                    logits,
                    following,
                    storage,
                    &mut scratch.pool,
                    width,
                    self.flash,
                    self.glp.as_ref().map(steering::Hook::from_policy),
                    &mut first,
                )?);
            }
            Ok::<_, anyhow::Error>(logits)
        })();
        let next = std::mem::take(&mut scratch.next);
        if encoded.is_ok() && !next.is_empty() {
            // Layer uploads own their bytes. Drain every command even when
            // a gather or GPU command fails before publication.
            let submitted = session.commit();
            tracing::debug!(start, rows, next = next.len(), "Flash-1017 Engram read-ahead");
            let prepared = (|| -> Result<()> {
                let ids = &mut self.hashes[..extra.engram.output_len(next.len())?];
                append.preview_text(next, ids)?;
                self.reader.prefetch_flash1017(ids, next.len())?.wait()?;
                Ok(())
            })();
            let tail = submitted.wait_until_completed();
            let lead = drain_prefix(first);
            drain_prefix(prefix)?;
            lead?;
            tail?;
            prepared?;
        } else if let Some(mut ahead) = started.filter(|_| encoded.is_ok()) {
            // Read this token's scores while the GPU goes on with the next.
            let scores = first.pop().context("missing scores command")?;
            drain_prefix(first)?;
            scores.watch_until_completed(awake(&device))?;
            scores.accumulate_gpu_busy();
            // Send layer one for the likely token before sampling. This
            // token is complete: if that fails, the next step reads the rows
            // itself, and reports what is wrong if it needs them.
            let early = (|| -> Result<()> {
                let likely = [ahead.token()?];
                if let Some(ids) = spare.get_mut(..extra.engram.output_len(1)?) {
                    let columns = extra.engram.columns_per_layer();
                    append.preview_text(&likely, ids)?;
                    let mut read = self.reader.prefetch_decode(ids)?;
                    let width = columns * extra.engram_head_dim as usize;
                    ahead.next.send(read.first_table(columns, 2 * columns)?, width)?;
                    read.park();
                }
                Ok(())
            })();
            if let Err(error) = early {
                tracing::debug!(%error, "rows for the likely next token were not read early");
            }
            scratch.ahead = Some(ahead);
        } else {
            // A failed gather still owns the first command. Drain all
            // submitted work before the poisoned append can be restored.
            let body = finish_layers(session, prefix, overlap_decode);
            drain_prefix(first)?;
            body?;
        }
        let logits = encoded?;
        ensure!(
            invalid.as_slice::<u32>()?[0] == 0,
            "invalid V4.1 activation, route or attention"
        );
        append.commit();
        scratch.primed = !next.is_empty();
        scratch.turns = turns;
        Ok(logits)
    }
}

fn finish_layers(
    session: GraphSession<'_>,
    prefix: Option<mlx_native::CommandEncoder>,
    writing: bool,
) -> Result<()> {
    // Drain even a partially encoded tail before rollback. Same-queue
    // ordering covers dependencies, not the earlier command's status.
    let tail = finish_step(session, writing);
    drain_prefix(prefix)?;
    tail?;
    Ok(())
}

fn finish_step(session: GraphSession<'_>, writing: bool) -> Result<()> {
    if !writing {
        return Ok(session.finish()?);
    }
    let limit = awake(session.device());
    let step = session.commit();
    step.watch_until_completed(limit)?;
    step.accumulate_gpu_busy();
    Ok(())
}

fn drain_prefix(prefix: impl IntoIterator<Item = mlx_native::CommandEncoder>) -> Result<()> {
    let mut result = Ok(());
    for command in prefix {
        match command.wait_until_completed() {
            Ok(()) => command.accumulate_gpu_busy(),
            Err(error) => result = result.and(Err(error.into())),
        }
    }
    result
}

impl<'a> Encode<'a, '_> {
    fn submit_layer_prefix(&mut self) -> Result<Option<mlx_native::CommandEncoder>> {
        let next = crate::inference::native_observation::encoder(self.device.command_encoder()?);
        let mut prefix = std::mem::replace(self.session.encoder_mut(), next);
        prefix.commit();
        Ok(Some(prefix))
    }

    fn embed(&mut self, tokens: &[u32]) -> Result<MlxBuffer> {
        Ok(self.embed_into(tokens, None)?.state)
    }

    fn embed_compact(
        &mut self,
        tokens: &[u32],
        ids: &mut Option<MlxBuffer>,
        previous: Option<MlxBuffer>,
    ) -> Result<MlxBuffer> {
        use mlx_native::ops::embedding_dense::{embedding_gather_bf16_hc4, EmbeddingDenseParams};
        let table = self.weights.raw_matrix_ref("token_embd.weight")?;
        let hidden = self.shape.hidden_dim();
        let vocab = self.cfg.vocab_size as usize;
        ensure!(
            table.shape == [vocab, hidden],
            "V4.1 token embedding shape drift"
        );
        let ids = match ids {
            Some(ids) => ids,
            slot => slot.insert(alloc(
                self.device,
                DType::U32,
                vec![self.rows],
                "token IDs",
            )?),
        };
        ids.as_mut_slice::<u32>()?.copy_from_slice(tokens);
        // The gather below writes all four streams of every row.
        let state = alloc_overwritten(
            self.device,
            previous,
            DType::BF16,
            vec![self.rows, 4, hidden],
            "BF16 HC embeddings",
        )?;
        self.session
            .barrier_between(&[table.buffer, ids], &[&state]);
        embedding_gather_bf16_hc4(
            self.session.encoder_mut(),
            self.registry,
            self.device,
            table.buffer,
            ids,
            &state,
            &EmbeddingDenseParams {
                vocab_size: vocab,
                embed_dim: hidden,
                n_tokens: self.rows,
            },
        )
        .context("encode Flash-1214 BF16 HC embedding gather")?;
        Ok(state)
    }

    /// The wide embeddings of a steered prompt, in the span before's buffers.
    /// The gather writes every plain row, the repeat all four streams.
    fn embed_steered(
        &mut self,
        tokens: &[u32],
        state: Option<MlxBuffer>,
        text: Option<[MlxBuffer; 2]>,
    ) -> Result<EmbeddingArena> {
        let (rows, hidden) = (self.rows, self.shape.hidden_dim());
        let [ids, gathered] = text.map_or([None, None], |old| old.map(Some));
        let get = |old, kind, shape| alloc_overwritten(self.device, old, kind, shape, "embeddings");
        let arena = EmbeddingArena {
            ids: get(ids, DType::U32, vec![rows])?,
            gathered: get(gathered, DType::F32, vec![rows, 1, hidden])?,
            state: get(state, DType::F32, vec![rows, 4, hidden])?,
        };
        self.embed_into(tokens, Some(arena))
    }

    fn embed_into(
        &mut self,
        tokens: &[u32],
        previous: Option<EmbeddingArena>,
    ) -> Result<EmbeddingArena> {
        let embedding = self.weights.raw_matrix_ref("token_embd.weight")?;
        let hidden = self.shape.hidden_dim();
        let mut arena = match previous {
            Some(arena) => arena,
            None => EmbeddingArena {
                ids: alloc(self.device, DType::U32, vec![self.rows], "token IDs")?,
                // The gather writes every plain row, the repeat all streams.
                gathered: alloc_overwritten(
                    self.device,
                    None,
                    DType::F32,
                    vec![self.rows, 1, hidden],
                    "gathered embeddings",
                )?,
                state: alloc_overwritten(
                    self.device,
                    None,
                    DType::F32,
                    vec![self.rows, 4, hidden],
                    "HC embeddings",
                )?,
            },
        };
        arena.ids.as_mut_slice::<u32>()?.copy_from_slice(tokens);
        Deepseek4Model::encode_embedding_hyper_state(
            self.session,
            self.registry,
            self.device,
            embedding.buffer,
            embedding.ggml_type,
            embedding.shape,
            &arena,
            self.rows,
            self.cfg.vocab_size as usize,
            hidden,
            4,
        )?;
        Ok(arena)
    }

    /// Rows of agents that write, not of a prompt.
    fn short(&self) -> bool {
        self.rows <= WRITING_ROWS || (self.joint && self.rows <= JOINT_ROWS)
    }

    /// Whether every kernel must give a row the bits it gets alone.
    fn writing(&self) -> bool {
        self.short()
            && self.floor.is_none()
            && matches!(self.weights, GraphWeights::Target(_))
    }

    fn fuse_singleton_hc(&self) -> bool {
        self.rows == 1 && self.floor.is_none() && mlx_native::tuned_m5(&self.device.name())
    }

    #[allow(clippy::too_many_arguments)]
    fn layers(
        &mut self,
        storage: &Storage,
        pass: &mut Forward<'_>,
        mut state: MlxBuffer,
        gather: Gather<'_>,
        first: &mut Vec<mlx_native::CommandEncoder>,
        width: usize,
        flash: bool,
        glp: Option<steering::Hook<'_>>,
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
        step: Step,
        tail: Option<&'a Rotary>,
        scratch: &mut PromptScratch<'_>,
        prefix: &mut Option<mlx_native::CommandEncoder>,
    ) -> Result<Option<MlxBuffer>> {
        // One wide layer covers the remaining host encode. Never pipeline
        // transient prompt buffers with unretained Metal references.
        let wide = matches!(step, Step::Encode | Step::Replay) && self.rows >= 2048;
        // Replay records the draft window in the last three layers. Layer zero
        // can start while the host encodes the remaining layers and the taps.
        let prompt = wide
            && (taps.is_none() || (step == Step::Replay && mlx_native::tuned_m5(&self.device.name())))
            && super::submission::retained_reference_pipeline_enabled();
        let decode = step == Step::All && (self.rows == 1 || (taps.is_some() && self.rows <= 6));
        let served_main = self.served.is_some()
            && matches!(self.shape, DeepSeek41Shape::Main)
            && text_mask.is_none()
            && !glp.is_some_and(steering::Hook::calibrates);
        let overlap = served_main && (prompt || decode);
        // The fused producers keep the same rounded update. Traces must see
        // the update before expansion, so use served_main. A steered layer
        // opts out below, only for the output its GLP file changes.
        let fuse = served_main
            && matches!(step, Step::All | Step::Last)
            && taps.is_none()
            && self.fuse_singleton_hc();
        // HC expansion already rounds to BF16. Keep that representation
        // between layers only when the initial embedding is exact too.
        // A steered layer leaves its coefficients beside it.
        let compact = wide
            && served_main
            && compact::keeps(glp)
            && self.weights.raw_matrix_ref("token_embd.weight")?.ggml_type
                == mlx_native::GgmlType::BF16;
        if compact && state.dtype() != DType::BF16 {
            // The prior Encode drained before this same-width chunk. Overwrite
            // its entire residual before any layer can consume it.
            state = match scratch.compact_state.take() {
                Some(out) => {
                    self.cast_into(&state, &out)?;
                    out
                }
                None => self.bf16(&state)?,
            };
        }
        // The leading text chunk has no predecessor to prime its read. Its
        // first layer needs no Engram data: submit the same prefix as usual
        // before joining the pending read. Later chunks are already primed.
        let lead = prompt
            && served_main
            && matches!(&gather, Gather::Reading(_))
            && self.served.is_some_and(|s| s.split > 0)
            && matches!(
                self.cfg.layer_plans.first(),
                Some(LayerPlan::Flash1017 {
                    engram_slot: None,
                    ..
                })
            );
        let early = lead
            || matches!(
                &gather,
                Gather::AfterFirst(..) | Gather::Verifying(_) | Gather::Staged(..)
            );
        let led = scratch.led.take();
        if early && led.is_none() {
            state = self.layer(
                0,
                &mut scratch.pool,
                storage,
                pass,
                state,
                LayerRows::Ready(&[]),
                width,
                flash,
                glp,
                taps,
                None,
                fuse,
            )?;
            // Decode and verification also submit a second prefix at
            // the normal decode boundary. Drain both before rollback.
            let command = self.submit_layer_prefix()?;
            if lead {
                *prefix = command;
            } else {
                first.extend(command);
            }
        }
        let mut start_layer = usize::from(early);
        let mut pending = None;
        // A written token waits for the first table only. The GPU is busy
        // with the layers before the second while storage reads that one.
        let Deepseek4Variant::V41Flash1017(extra) = &self.cfg.variant else {
            unreachable!()
        };
        let columns = extra.engram.columns_per_layer();
        let mut both = None;
        let mut selected: &[half::bf16] = match gather {
            Gather::Staged(job, ids, later) => {
                let (next, read) = job.wait_then(ids, |rows| {
                    self.layer(
                        1,
                        &mut scratch.pool,
                        storage,
                        pass,
                        state,
                        LayerRows::Ready(rows),
                        width,
                        flash,
                        glp,
                        taps,
                        None,
                        false,
                    )
                })?;
                state = next;
                start_layer = 2;
                pending = Some((later, read));
                &[]
            }
            Gather::Reading(job) | Gather::Verifying(job) => job.wait()?,
            Gather::Ready(rows) => rows,
            Gather::AfterFirst(reader, ids) => match extra.engram.layers() {
                &[now, later] => {
                    // The read may have begun before this token was sampled.
                    let read = match reader.resumes(ids) {
                        true => reader.resume()?,
                        false => reader.prefetch_decode(ids)?,
                    };
                    both = Some((now as usize, later as usize, read));
                    &[]
                }
                _ => reader.prefetch_decode(ids)?.wait()?,
            },
        };
        if let Some(mut led) = led {
            if !led.sent() {
                let (_, _, read) = both.as_mut().context("no table for a token started early")?;
                led.send(read.first_table(columns, 2 * columns)?, width)?;
            }
            let (next, command) = led.into_sent()?;
            state = next;
            first.push(command);
            start_layer = 2;
        }
        let mut cropped = None;
        for layer in start_layer..self.cfg.layer_plans.len() {
            if pending.as_ref().is_some_and(|(later, _)| *later == layer) {
                *prefix = self.submit_layer_prefix()?;
                selected = pending.take().unwrap().1.wait()?;
            }
            if both.as_ref().is_some_and(|(_, later, _)| *later == layer) {
                selected = both.take().unwrap().2.wait()?;
            }
            let rows = match &mut both {
                Some((now, _, read)) if *now == layer => read.first_table(columns, 2 * columns)?,
                _ => selected,
            };
            if matches!(step, Step::Encode | Step::Replay)
                && self.served.is_some_and(|s| layer == s.split)
            {
                self.compress_split(layer, storage, pass, &state, &mut scratch.pool, glp)?;
                if step == Step::Encode {
                    if compact {
                        scratch.compact_state = Some(state);
                    }
                    return Ok(None);
                }
                cropped = ced::tail_mask(text_mask, self.rows)?;
                let tail = tail.context("missing CED phases")?;
                state = self.replay_tail(layer, pass, &state, tail, glp)?;
                if state.dtype() == DType::BF16 {
                    // Only the replay window enters the F32 decoder and draft taps.
                    state = self.f32(&state)?;
                }
            }
            state = self.layer(
                layer,
                &mut scratch.pool,
                storage,
                pass,
                state,
                LayerRows::Ready(rows),
                width,
                flash,
                glp,
                taps,
                cropped.as_ref().or(text_mask),
                fuse,
            )?;
            // Layers zero and one run ahead of a written token. The next one
            // goes out alone, so that it arrives before they end.
            let cut = match prompt {
                true => layer == 0,
                false => decode_cut(layer + 1) || (self.rows == 1 && layer == 2),
            };
            if overlap && cut {
                first.extend(prefix.take());
                *prefix = self.submit_layer_prefix()?;
            }
        }
        if overlap && !prompt && self.rows == 1 {
            // The host sleeps until the layers are done and then watches for
            // the end of the scores, which are a short command of their own.
            first.extend(prefix.take());
            *prefix = self.submit_layer_prefix()?;
        }
        self.logits(&state, pass, step).map(Some)
    }

    /// The next steps of a wide pass may reuse what the last ones dropped. A
    /// narrow pass is not worth the barrier.
    fn reclaim(&mut self) {
        if self.rows >= joint::MIN_SLICE {
            self.session.barrier();
            reclaim_scratch();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_residual(
        &mut self,
        layer: usize,
        storage: &Storage,
        pass: &mut Forward<'_>,
        input: &MlxBuffer,
        selected: LayerRows<'_>,
        width: usize,
        flash: bool,
        glp: Option<steering::Hook<'_>>,
        glp_coefficients: Option<&MlxBuffer>,
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
        fuse: bool,
        reuse: Option<MlxBuffer>,
    ) -> Result<MlxBuffer> {
        // Standard projection needs completed output-B, which a fused kernel
        // would not leave. Output-B expands one row only; the experts expand
        // verification rows too.
        let fuse =
            fuse && self.rows == 1 && !glp.is_some_and(|hook| hook.steers_attention(layer));
        let injected = self.layer_engram(layer, input, selected, width, text_mask)?;
        if injected.is_some() {
            self.reclaim();
        }
        let state = injected.as_ref().unwrap_or(input);
        if let Some(taps) = taps {
            taps.record(self, layer, state)?;
        }
        let forms = self.attention_forms(layer)?;
        let (x, packed, post, comb) = pass.attention_pre_mix(layer, |prev, next| {
            self.hc_pre_with(layer, "attn", state, prev, next, forms, Self::decode_input)
        })?;
        let x = linear::ProjectionInput::with_other(&x, packed);
        let buffers = storage.layer(layer, self.start + self.rows)?;
        // Joint Encode supplies a persistent residual because its attention
        // scratch is recycled before the grouped FFN. Do not offer that
        // buffer to a fused kernel on the ordinary standalone path.
        let mid = if fuse {
            Some(self.hc_output(state)?)
        } else {
            reuse
        };
        let mut expansion = mid.as_ref().filter(|_| fuse).map(|stream| hc::Expansion {
            residual: state,
            post: &post,
            comb: &comb,
            stream,
        });
        let y = self
            .attention(layer, x, pass, &buffers, flash, &mut expansion)
            .with_context(|| format!("V4.1 attention at layer {layer}"))?;
        if self.joins_steering(layer, glp, state) {
            let out = match mid {
                Some(stream) => stream,
                None => self.steered_mid(state)?,
            };
            self.hc_post_steered(layer, glp, state, &y, &post, &comb, &out, false)?;
            return Ok(out);
        }
        self.steer_standard(layer, glp, glp_coefficients, &y, false)?;
        // Only a packed producer takes the offer. Dense projections still
        // run the standalone HC kernel, even on the same device.
        if let Some(out) = mid.as_ref().filter(|_| !fuse || expansion.is_some()) {
            self.hc_post_into(state, &y, &post, &comb, out)?;
        }
        let state = match mid {
            Some(stream) => stream,
            None => self.hc_post(state, &y, &post, &comb)?,
        };
        self.steer_lifted(layer, glp, glp_coefficients, &state, &y, &post)?;
        Ok(state)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        layer: usize,
        scratch: &mut MlxBufferPool,
        storage: &Storage,
        pass: &mut Forward<'_>,
        input: MlxBuffer,
        selected: LayerRows<'_>,
        width: usize,
        flash: bool,
        glp: Option<steering::Hook<'_>>,
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
        fuse: bool,
    ) -> Result<MlxBuffer> {
        if let (Some(steering::Hook::Standard(bound)), DType::BF16) = (glp, input.dtype()) {
            ensure!(text_mask.is_none(), "compact steering with an image");
            return self.compact_layer(
                layer, scratch, storage, pass, input, selected, width, flash, bound,
            );
        }
        // Verification owns its pending projections outside layer scratch.
        // Only B3 holds immutable views until the whole submission finishes.
        let recycle = true;
        let _layer = recycle.then(|| LayerScratch::enter(scratch));
        let glp_coefficients = self.standard_coefficients(layer, glp)?;
        let state = self.attention_residual(
            layer, storage, pass, &input, selected, width, flash, glp,
            glp_coefficients.as_ref(), taps, text_mask, fuse, None,
        )?;
        self.reclaim();
        // The residual is steered after expansion, the FFN output before it.
        let fuse = fuse && !glp.is_some_and(|hook| hook.steers_ffn(layer));
        let mut queued = None;
        let forms = self.ffn_forms(layer)?;
        let (x, packed, post, comb) = pass.ffn_pre_mix(layer, |prev, next| {
            self.hc_pre_with(layer, "ffn", &state, prev, next, forms, |graph, input| {
                if fuse && text_mask.is_none() {
                    queued = graph.queue_shared_first(layer, input)?;
                    if queued.is_some() {
                        return Ok(());
                    }
                }
                graph.decode_input(input)
            })
        })?;
        let mut expansion = fuse.then_some(hc::Expansion {
            residual: &state,
            post: &post,
            comb: &comb,
            stream: &input,
        });
        let y = match queued {
            Some(ready) => self.finish_shared_first(&x, ready, &mut expansion),
            None => {
                let x = linear::ProjectionInput::with_other(&x, packed);
                self.ffn(layer, x, text_mask, &mut expansion, glp)
            }
        }
            .with_context(|| format!("V4.1 FFN at layer {layer}"))?;
        self.steer(layer, glp, GlpHookPoint::FfnOutPreResidual, &y)?;
        // Experts that already expanded their update save more than one step
        // for expansion and steering would. Otherwise take that step.
        let joined =
            (!fuse || expansion.is_some()) && self.joins_steering(layer, glp, &input);
        // Attention has consumed the old residual. Only this lane's own
        // embedding (or CED tail view) carries state across layer boundaries.
        let state = if joined {
            self.hc_post_steered(layer, glp, &state, &y, &post, &comb, &input, true)?;
            self.session.barrier();
            return Ok(input);
        } else if recycle {
            if !fuse || expansion.is_some() {
                self.hc_post_into(&state, &y, &post, &comb, &input)?;
            }
            self.session.barrier();
            input
        } else {
            self.hc_post(&state, &y, &post, &comb)?
        };
        self.steer(layer, glp, GlpHookPoint::ResidualStreamPostLayer, &state)?;
        self.steer_standard(layer, glp, glp_coefficients.as_ref(), &state, true)?;
        Ok(state)
    }
}
