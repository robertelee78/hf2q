//! DSpark forward_spec. Only confirmed main features enter the three windows;
//! block KV dies with the dispatch. Verification and acceptance are separate.
use super::super::dspark::{DsparkStorage, DsparkWeights};
use super::super::forward_support::{alloc_host_input, alloc_persistent};
use super::super::residency::{MatvecKernels, RawMatrixRef};
use super::*;
use mlx_native::ops::deepseek41_attention::dispatch_deepseek41_dspark_attention;
use mlx_native::ops::deepseek41_decode::dispatch_deepseek41_dspark_decode;
use mlx_native::ops::feature_concat::dispatch_feature_concat_f32;
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy;
use std::ops::Range;

mod pipeline;
#[cfg(test)]
pub(super) use pipeline::FAIL_AFTER_SUBMIT;
mod seed;
pub(super) use seed::{PackedTaps, Seed};

const WINDOW: usize = 128;
const DIM: usize = 512;
pub(super) const STAGES: usize = 3;

#[derive(Clone, Copy)]
pub(super) enum GraphWeights<'a> {
    Target(&'a Deepseek4Weights),
    Draft(&'a DsparkWeights),
}

impl<'a> GraphWeights<'a> {
    pub(super) fn projection_ref(self, name: &str) -> Result<(RawMatrixRef<'a>, mlx_native::GgmlType)> {
        match self {
            Self::Target(weights) => Ok(weights.projection_ref(name)?),
            Self::Draft(_) => {
                let w = self.raw_matrix_ref(name)?;
                let ty = w.ggml_type;
                Ok((w, ty))
            }
        }
    }

    pub(super) fn raw_matrix_ref(self, name: &str) -> Result<RawMatrixRef<'a>> {
        let weights = match self {
            Self::Target(weights) => return Ok(weights.raw_matrix_ref(name)?),
            Self::Draft(weights) => weights,
        };
        let matrix = match name {
            "token_embd.weight" => weights.target_embedding(),
            "output.weight" => weights.target_head(),
            _ => weights.tensor(name)?,
        };
        Ok(RawMatrixRef {
            buffer: matrix.buffer,
            ggml_type: matrix.ggml_type,
            shape: matrix.shape,
            matvec: MatvecKernels::Stock,
        })
    }

    pub(super) fn raw_matrix(self, name: &str) -> Result<&'a MlxBuffer> {
        Ok(self.raw_matrix_ref(name)?.buffer)
    }

    pub(super) fn f32_state(self, name: &str) -> Result<&'a MlxBuffer> {
        match self {
            Self::Target(weights) => Ok(weights.f32_state(name)?),
            Self::Draft(weights) => {
                let buf = weights.tensor(name)?.buffer;
                ensure!(buf.dtype() == DType::F32, "expected F32 DSpark {name}");
                Ok(buf)
            }
        }
    }
}

/// Three private KV tiles and their own validation flag. These never alias
/// the live draft rings. Only capture() may publish an accepted prefix.
pub(super) struct Projected {
    weights: Arc<DsparkWeights>,
    invalid: MlxBuffer,
    windows: [MlxBuffer; STAGES],
}

/// Owned concatenation of the last three post-Engram attention inputs.
/// The owning slot and absolute positions are carried through chunk slicing.
pub struct MainTaps {
    slot: Arc<Deepseek4Config>,
    lane: usize,
    start: usize,
    values: MlxBuffer,
    mean: MlxBuffer,
    pub(super) projected: Option<Projected>,
}

fn allocate_rows(
    device: &MlxDevice,
    cfg: &Deepseek4Config,
    rows: usize,
) -> Result<(MlxBuffer, MlxBuffer)> {
    let width = cfg.hidden_size as usize * STAGES;
    let mut mean = alloc_host_input(device, DType::F32, vec![rows, 4], "HC mean")?;
    mean.as_mut_slice::<f32>()?.fill(0.25);
    let values = alloc_persistent(device, DType::F32, vec![rows, width], "DSpark main inputs")?;
    Ok((values, mean))
}

impl MainTaps {
    #[cfg(test)]
    pub(crate) fn verify_private(&mut self, eligible: bool, reject: bool) -> Result<()> {
        if !eligible {
            ensure!(self.projected.is_none(), "unexpected private projection");
            return Ok(());
        }
        let projected = self
            .projected
            .as_mut()
            .context("missing private projection")?;
        let flag = &mut projected.invalid.as_mut_slice::<u32>()?[0];
        ensure!(*flag == 0, "unexpected private projection fault");
        if reject {
            *flag = 1;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn captured_values(&self) -> Result<&[f32]> {
        Ok(self.values.as_logical_slice::<f32>()?)
    }

    pub(super) fn allocate(model: &Flash1017, rows: usize) -> Result<Self> {
        Self::for_suffix(model, rows, rows)
    }

    pub(super) fn for_suffix(model: &Flash1017, input_rows: usize, rows: usize) -> Result<Self> {
        let start =
            model.cache.position() + input_rows.checked_sub(rows).context("invalid tap suffix")?;
        Self::for_slot(model.ctx.device(), &model.cfg, 0, start, rows)
    }

    fn for_slot(
        device: &MlxDevice,
        cfg: &Arc<Deepseek4Config>,
        lane: usize,
        start: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_ENGRAM_CHUNK_TOKENS).contains(&rows),
            "invalid tap length"
        );
        let (values, mean) = allocate_rows(device, cfg, rows)?;
        Ok(Self {
            slot: cfg.clone(),
            lane,
            start,
            values,
            mean,
            projected: None,
        })
    }

    fn committed_end(
        &self,
        model: &mut Flash1017,
        slot: usize,
        start: usize,
        rows: &Range<usize>,
    ) -> Result<usize> {
        ensure!(
            self.lane == slot && Arc::ptr_eq(&self.slot, &model.cfg),
            "foreign DSpark taps"
        );
        ensure!(
            !rows.is_empty()
                && rows.end <= self.values.shape()[0]
                && self.start + rows.start == start
                && self.start + rows.end <= model.cache_at(slot)?.position(),
            "noncontiguous DSpark main input"
        );
        Ok(self.start + rows.end)
    }

    fn features(&self, rows: Range<usize>) -> Result<MlxBuffer> {
        let width = self.values.shape()[1];
        let offset = rows.start * width * size_of::<f32>();
        Ok(self
            .values
            .slice_view(offset as u64, rows.len() * width)
            .with_shape(vec![rows.len(), width])?)
    }

    pub(super) fn record(
        &self,
        graph: &mut Encode<'_, '_>,
        layer: usize,
        state: &MlxBuffer,
    ) -> Result<()> {
        record(graph, layer, state, &self.mean, &self.values)
    }
}

fn record(
    graph: &mut Encode<'_, '_>,
    layer: usize,
    state: &MlxBuffer,
    weights: &MlxBuffer,
    values: &MlxBuffer,
) -> Result<()> {
    let Some(index) = layer.checked_sub(graph.cfg.layer_plans.len() - STAGES) else {
        return Ok(());
    };
    let mean = graph.collapse(state, weights)?;
    let hidden = graph.shape.hidden_dim();
    graph.session.barrier_between(&[&mean], &[values]);
    dispatch_feature_concat_f32(
        graph.session.encoder_mut(),
        graph.registry,
        graph.device.metal_device(),
        &mean,
        values,
        graph.rows.try_into()?,
        hidden as u32,
        (index * hidden) as u32,
        (STAGES * hidden) as u32,
    )?;
    Ok(())
}

pub struct DraftBlock {
    /// Seed followed by the greedy Markov-conditioned tokens.
    pub ids: MlxBuffer,
    pub logits: MlxBuffer,
    pub confidence: MlxBuffer,
    /// Best score in each part of the vocabulary, when the logits stay raw.
    pub(super) candidates: Option<MlxBuffer>,
    pub(super) leads: bool,
}

/// Token IDs, raw confidence, and the lead of each guess over its runner-up,
/// which is empty unless one agent decodes.
pub(crate) type Forecast = (MlxBuffer, MlxBuffer, Vec<f32>);

pub struct Draft {
    slot: Arc<Deepseek4Config>,
    weights: Arc<DsparkWeights>,
    shape: DeepSeek41Shape,
    // A bound draft borrows its windows and cursor from the current cache on
    // every call. Only standalone oracle replay owns a second set of rings.
    standalone: Option<Standalone>,
}

struct Standalone {
    rings: [MlxBuffer; STAGES],
    position: Option<usize>,
}

impl Draft {
    /// The caller authenticates the companion against this target publication.
    pub fn new(model: &Flash1017, weights: Arc<DsparkWeights>) -> Result<Self> {
        let cfg = weights.config();
        let shape = match model.shape {
            DeepSeek41Shape::Main(_) => DeepSeek41Shape::Dspark,
            DeepSeek41Shape::SyntheticMain => DeepSeek41Shape::SyntheticDspark,
            _ => anyhow::bail!("expected V4.1 target geometry"),
        };
        let layers = model.cfg.layer_plans.len();
        ensure!(
            weights.storage() == DsparkStorage::Bf16
                && weights.target_embedding().buffer.dtype() == DType::BF16
                && weights.target_head().buffer.dtype() == DType::BF16,
            "DSpark exact forward requires lossless companion and target"
        );
        ensure!(
            cfg.hidden_size == shape.hidden_dim()
                && cfg.vocab_size == model.cfg.vocab_size as usize
                && cfg.experts == shape.experts()
                && cfg.experts_per_token == shape.top_k()
                && cfg.feed_forward_size == shape.intermediate_dim()
                && cfg.output_lora_rank == model.cfg.o_lora_rank as usize
                && cfg.output_groups == model.cfg.output_groups as usize
                && cfg.target_layers.map(|i| i as usize) == [layers - 3, layers - 2, layers - 1],
            "incompatible DSpark target"
        );
        let ring = || {
            alloc_persistent(
                model.ctx.device(),
                DType::BF16,
                vec![1, WINDOW, DIM],
                "DSpark KV",
            )
        };
        let standalone = if model.identity.has_draft() {
            None
        } else {
            Some(Standalone {
                rings: [ring()?, ring()?, ring()?],
                position: Some(0),
            })
        };
        Ok(Self {
            slot: model.cfg.clone(),
            weights,
            shape,
            standalone,
        })
    }

    /// Number of proposals, excluding the target-sampled anchor.
    pub fn block_size(&self) -> usize {
        self.weights.config().block_size
    }

    pub(super) fn check_target(&self, model: &Flash1017) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.slot, &model.cfg) && model.identity.has_draft(),
            "expected the bound DSpark cache"
        );
        Ok(())
    }

    // The verification tail still owns the session and its prepared phases.
    // Encode after the layer scratch has left scope. Preserve the target's
    // validation flag even when a rejected draft row proves invalid.
    pub(super) fn project_verified(
        &self,
        target: &mut Encode<'_, '_>,
        taps: &MainTaps,
    ) -> Result<Option<Projected>> {
        if !matches!(self.shape, DeepSeek41Shape::Dspark)
            || target.device.name() != "Apple M5 Ultra"
            || target.start + target.rows > self.weights.config().context_length
        {
            return Ok(None);
        }
        // The private tiles outlive the draw. This runs outside LayerScratch;
        // overlap_decode limits verification to the row-independent fold.
        debug_assert!(target.rows <= 6);
        let invalid = target.device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut graph = Encode {
            session: target.session,
            split_router: false,
            registry: target.registry,
            device: target.device,
            cfg: target.cfg,
            weights: GraphWeights::Draft(&self.weights),
            served: target.served,
            floor: None,
            shape: self.shape,
            start: target.start,
            rows: target.rows,
            invalid: &invalid,
            rotary: target.rotary,
        };
        let main = graph.draft_main(&taps.values)?;
        let mut stage = |layer| {
            let mut input = linear::ProjectionInput::new(&main);
            graph.window(layer, &mut input, &target.rotary.base)
        };
        let windows = [stage(0)?, stage(1)?, stage(2)?];
        Ok(Some(Projected {
            weights: self.weights.clone(),
            invalid,
            windows,
        }))
    }

    /// Append only the retained target rows. The transaction owner restores
    /// the cache on failure, including any partially written draft windows.
    pub fn capture(
        &self,
        model: &mut Flash1017,
        taps: &MainTaps,
        rows: Range<usize>,
    ) -> Result<()> {
        self.capture_at(model, 0, taps, rows)
    }

    pub(super) fn capture_at(
        &self,
        model: &mut Flash1017,
        slot: usize,
        taps: &MainTaps,
        rows: Range<usize>,
    ) -> Result<()> {
        self.check_target(model)?;
        let served = model.served.is_some();
        let cache = model.cache_at(slot)?;
        let mut start = cache.progress().draft;
        // A completed CED replay overwrites every draft key. No row from
        // the stale interval may be read or advertised as a partial hit.
        if served
            && start < taps.start
            && rows == (0..WINDOW)
            && taps.start + WINDOW == cache.position()
            && cache.progress().decoder == cache.position()
        {
            start = taps.start;
        }
        let end = taps.committed_end(model, slot, start, &rows)?;
        ensure!(
            end <= self.weights.config().context_length,
            "DSpark context exhausted"
        );
        if let Some(Projected {
            weights,
            windows,
            invalid,
        }) = &taps.projected
        {
            ensure!(
                Arc::ptr_eq(weights, &self.weights),
                "foreign draft projection"
            );
            // A fault on a rejected row must not fail the accepted prefix.
            // Re-evaluate only the kept rows on the existing path below.
            if invalid.as_slice::<u32>()?[0] == 0 {
                let mut rings = model.cache_at(slot)?.draft_views()?;
                let offset = start % WINDOW;
                let first = rows.len().min(WINDOW - offset);
                let rest = rows.len() - first;
                for (ring, window) in rings.iter_mut().zip(windows) {
                    let src = window.as_logical_slice::<u16>()?;
                    let dst = ring.as_logical_mut_slice::<u16>()?;
                    let src = &src[rows.start * DIM..rows.end * DIM];
                    dst[offset * DIM..(offset + first) * DIM].copy_from_slice(&src[..first * DIM]);
                    dst[..rest * DIM].copy_from_slice(&src[first * DIM..]);
                }
                return model.cache_at(slot)?.publish_draft(end);
            }
            tracing::debug!(
                start,
                end,
                "recomputing retained DSpark rows after private projection fault"
            );
        }
        // Nothing reads a window mid-capture. Earlier rows of a long chunk
        // would be overwritten before the next proposal, so skip their FC too.
        let keep = rows.len().min(WINDOW);
        let features = taps.features(rows.end - keep..rows.end)?;
        let rings = model.cache_at(slot)?.draft_views()?;
        submit(
            model,
            &self.weights,
            self.shape,
            end - keep,
            keep,
            None,
            |graph| {
                let main = graph.draft_main(&features)?;
                graph.capture_windows(&main, &rings)?;
                Ok(None)
            },
        )?;
        model.cache_at(slot)?.publish_draft(end)
    }

    /// The anchor is not in the cache yet. Block KV is temporary; neither
    /// the draft windows nor any target state advance on this path.
    pub fn propose(&self, model: &mut Flash1017, first: u32) -> Result<DraftBlock> {
        self.propose_at(model, 0, first)
    }

    pub(crate) fn propose_at(
        &self,
        model: &mut Flash1017,
        slot: usize,
        first: u32,
    ) -> Result<DraftBlock> {
        self.proposal(model, slot, first, HeadOutput::Owned, None, false, |block| block)
    }

    /// The serving policy reads IDs and confidence only. Discard the full
    /// Markov logits after validation, before recycling the proposal arena.
    /// On a served slot this also stages the anchor for the ensuing verify.
    #[cfg(test)]
    pub(crate) fn predict(
        &self,
        model: &mut Flash1017,
        first: u32,
        dice: Option<crate::core::token_noise::Dice>,
    ) -> Result<Forecast> {
        self.proposal(model, 0, first, HeadOutput::ProposalScratch { leads: true }, dice, true, |block| {
            block.forecast()
        })?
    }

    /// A joint verify gathers all seeds together, after all proposals finish.
    pub(crate) fn predict_at(
        &self,
        model: &mut Flash1017,
        slot: usize,
        first: u32,
        dice: Option<crate::core::token_noise::Dice>,
        leads: bool,
    ) -> Result<Forecast> {
        self.proposal(
            model,
            slot,
            first,
            HeadOutput::ProposalScratch { leads },
            dice,
            false,
            DraftBlock::forecast,
        )?
    }

    fn proposal_start(&self, cache: &Cache, first: u32) -> Result<usize> {
        let position = cache.progress().draft;
        ensure!(
            position != 0 && position == cache.position(),
            "DSpark windows are not current"
        );
        let cfg = self.weights.config();
        ensure!(
            (first as usize) < cfg.vocab_size && position + cfg.block_size <= cfg.context_length,
            "DSpark seed or context out of range"
        );
        Ok(position)
    }

    fn proposal<T>(
        &self,
        model: &mut Flash1017,
        slot: usize,
        first: u32,
        output: HeadOutput,
        dice: Option<crate::core::token_noise::Dice>,
        prefetch: bool,
        finish: impl FnOnce(DraftBlock) -> T,
    ) -> Result<T> {
        self.check_target(model)?;
        ensure!(
            slot == 0 || !prefetch,
            "Engram seed prefetch requires slot zero"
        );
        let cache = model.cache_at(slot)?;
        let position = self.proposal_start(cache, first)?;
        let rings = cache.draft_views()?;
        // One fixed-width proposal per cycle. Its host inputs and GPU scratch
        // stay unique until submit drains, even on a partial encode failure.
        let mut pool = model.proposal_pool.take();
        let scratch = pool.as_mut();
        #[cfg(test)]
        let scratch = scratch.filter(|_| !trace::capturing());
        let cycle = scratch.map(LayerScratch::enter);
        let result = submit(
            model,
            &self.weights,
            self.shape,
            position,
            self.block_size(),
            prefetch.then_some(first),
            |graph| {
                graph.draft_stages(
                    first,
                    &self.weights,
                    &rings,
                    None,
                    Some(graph.rotary),
                    output,
                    dice,
                    None,
                )
            },
        )
        .map(|block| block.map(finish));
        drop(cycle);
        model.proposal_pool = pool;
        result?.context("missing DSpark proposal")
    }

    /// Seed with a prompt prefix at zero. Subsequent calls advance one main
    /// token, not one draft block. A failed submission invalidates the rings.
    pub fn forward(
        &mut self,
        model: &mut Flash1017,
        taps: &MainTaps,
        rows: Range<usize>,
        first: u32,
    ) -> Result<Option<DraftBlock>> {
        ensure!(Arc::ptr_eq(&self.slot, &model.cfg), "foreign DSpark slot");
        let standalone = self
            .standalone
            .as_mut()
            .context("expected standalone DSpark")?;
        let start = standalone.position.context("discard failed DSpark state")?;
        let end = taps.committed_end(model, 0, start, &rows)?;
        ensure!(
            start == 0 || rows.len() == 1,
            "expected one DSpark main row"
        );
        let cfg = self.weights.config();
        ensure!(
            (first as usize) < cfg.vocab_size
                && end <= cfg.context_length
                && (start == 0 || end + cfg.block_size <= cfg.context_length),
            "DSpark seed or context out of range"
        );
        let features = taps.features(rows)?;
        let block = (start != 0)
            .then(|| {
                Rotary::for_forward(
                    model.ctx.device(),
                    &self.slot,
                    end,
                    cfg.block_size,
                    model.served.is_some(),
                )
            })
            .transpose()?;
        let result = submit(
            model,
            &self.weights,
            self.shape,
            start,
            end - start,
            None,
            |graph| {
                if let Some(block) = &block {
                    graph.prepare_phases(block, end)?;
                }
                standalone.position = None;
                let main = graph.draft_main(&features)?;
                // The standalone B3 seed trace includes initial residuals and HC
                // mixes, even though it does not produce predictions.
                if block.is_none() && !cfg!(test) {
                    graph.capture_windows(&main, &standalone.rings)?;
                    return Ok(None);
                }
                graph.draft_stages(
                    first,
                    &self.weights,
                    &standalone.rings,
                    Some(&main),
                    block.as_ref(),
                    HeadOutput::Owned,
                    None,
                    None,
                )
            },
        )?;
        standalone.position = Some(end);
        Ok(result)
    }
}

fn submit(
    model: &mut Flash1017,
    weights: &DsparkWeights,
    shape: DeepSeek41Shape,
    start: usize,
    rows: usize,
    seed: Option<u32>,
    encode: impl FnOnce(&mut Encode<'_, '_>) -> Result<Option<DraftBlock>>,
) -> Result<Option<DraftBlock>> {
    // The target has already drawn this token. Overlap its random reads
    // with the proposal, without appending to either cache or draft ring.
    let pending = if let Some(token) = seed.filter(|_| model.served.is_some()) {
        let Deepseek4Variant::V41Flash1017(extra) = &model.cfg.variant else {
            unreachable!()
        };
        let ids = &mut model.hashes[..extra.engram.output_len(1)?];
        model.cache.preview_seed(token, ids)?;
        Some(model.reader.prefetch_decode(ids)?)
    } else {
        None
    };
    let (executor, registry) = model.ctx.split();
    let device = executor.device();
    let rotary = Rotary::for_forward(device, &model.cfg, start, rows, model.served.is_some())?;
    let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
    let mut session = executor
        .begin()
        .map(crate::inference::native_observation::session)?;
    let mut graph = Encode {
        session: &mut session,
        split_router: false,
        registry,
        device,
        cfg: &model.cfg,
        weights: GraphWeights::Draft(weights),
        served: model.served.as_ref(),
        floor: None,
        shape,
        start,
        rows,
        invalid: &invalid,
        rotary: &rotary,
    };
    let encoded = graph
        .prepare_phases(&rotary, start)
        .and_then(|_| encode(&mut graph));
    // Even a partially encoded window update must settle before rollback.
    session.finish()?;
    let result = encoded?;
    if let Some(job) = pending {
        job.wait()?;
    }
    validate_result(weights, &invalid, result.as_ref())?;
    Ok(result)
}

fn validate_result(
    weights: &DsparkWeights,
    invalid: &MlxBuffer,
    result: Option<&DraftBlock>,
) -> Result<()> {
    ensure!(
        invalid.as_slice::<u32>()?[0] == 0,
        "invalid DSpark activation, route or attention"
    );
    if let Some(output) = result {
        let cfg = weights.config();
        ensure!(
            output
                .ids
                .as_logical_slice::<i32>()?
                .iter()
                .all(|&id| (id as usize) < cfg.vocab_size)
                && output
                    .confidence
                    .as_logical_slice::<f32>()?
                    .iter()
                    .all(|x| x.is_finite()),
            "invalid DSpark prediction"
        );
    }
    Ok(())
}

impl Encode<'_, '_> {
    fn draft_main(&mut self, features: &MlxBuffer) -> Result<MlxBuffer> {
        let projection = self.linear(features, "fc.weight", true, true)?;
        self.norm(&projection, "enc.output_norm.weight")
    }

    fn capture_windows(&mut self, main: &MlxBuffer, rings: &[MlxBuffer; STAGES]) -> Result<()> {
        for (layer, ring) in rings.iter().enumerate() {
            self.capture_window(layer, main, ring)?;
        }
        Ok(())
    }

    fn capture_window(&mut self, layer: usize, main: &MlxBuffer, ring: &MlxBuffer) -> Result<()> {
        let mut input = linear::ProjectionInput::new(main);
        #[cfg(test)]
        let kv = trace::main_kv(layer, || self.window(layer, &mut input, &self.rotary.base))?;
        #[cfg(not(test))]
        let kv = self.window(layer, &mut input, &self.rotary.base)?;
        self.write_window(&kv, ring)
    }

    fn write_window(&mut self, kv: &MlxBuffer, ring: &MlxBuffer) -> Result<()> {
        let keep = self.rows.min(WINDOW);
        let skip = self.rows - keep;
        let tail = kv.slice_view((skip * DIM * 2) as u64, keep * DIM);
        self.session.barrier_between(&[&tail], &[ring]);
        dispatch_kv_cache_copy(
            self.session.encoder_mut(),
            self.registry,
            self.device.metal_device(),
            &tail,
            ring,
            ((self.start + skip) % WINDOW) as u32,
            DIM as u32,
            keep as u32,
            WINDOW as u32,
            true,
        )?;
        Ok(())
    }

    // Standalone replay interleaves main projections and block attention.
    // Bound proposals instead start at the already published main cursor.
    fn draft_stages(
        &mut self,
        first: u32,
        weights: &DsparkWeights,
        rings: &[MlxBuffer; STAGES],
        main: Option<&MlxBuffer>,
        block: Option<&Rotary>,
        output: HeadOutput,
        dice: Option<crate::core::token_noise::Dice>,
        mut lead: Option<&mut Option<mlx_native::CommandEncoder>>,
    ) -> Result<Option<DraftBlock>> {
        let cfg = weights.config();
        let main_rows = if main.is_some() { self.rows } else { 0 };
        let committed = self.start + main_rows;
        let mut tokens = [cfg.noise_token_id; 5];
        tokens[0] = first;
        self.rows = cfg.block_size;
        let mut state = self.embed(&tokens[..self.rows])?;
        let mut previous = alloc_host_input(
            self.device,
            DType::F32,
            vec![self.rows, 4],
            "DSpark pre-mix",
        )?;
        for row in previous.as_mut_slice::<f32>()?.chunks_exact_mut(4) {
            row.copy_from_slice(&[1., 0., 0., 0.]);
        }
        let next = alloc(
            self.device,
            DType::F32,
            vec![self.rows, 4],
            "DSpark next mix",
        )?;
        for (layer, ring) in rings.iter().enumerate() {
            #[cfg(test)]
            trace::hold(&format!("blk.{layer}.residual_in"), &state)?;
            if let Some(main) = main {
                self.rows = main_rows;
                self.capture_window(layer, main, ring)?;
                self.rows = cfg.block_size;
            }
            if let Some(block) = block {
                let (x, post, comb) = self.hc_pre(layer, "attn", &state, &previous, &next)?;
                let y = self.draft_attention(layer, &x, ring, &block.base, committed)?;
                state = self.hc_post(&state, &y, &post, &comb)?;
                if let Some(command) = lead.take() {
                    // Start the first attention while encoding the rest of this proposal.
                    *command = self.submit_layer_prefix()?;
                    #[cfg(test)]
                    ensure!(!FAIL_AFTER_SUBMIT.get(), "injected proposal failure");
                }
                let (x, post, comb) = self.hc_pre(layer, "ffn", &state, &next, &previous)?;
                let y = self.ffn(layer, linear::ProjectionInput::new(&x), None, &mut None, None)?;
                state = self.hc_post(&state, &y, &post, &comb)?;
            } else {
                #[cfg(test)]
                for key in ["hc_attn.previous", "hc_ffn.next"] {
                    trace::hold(&format!("blk.{layer}.{key}"), &previous)?;
                }
            }
            #[cfg(test)]
            trace::hold(&format!("blk.{layer}.residual_out"), &state)?;
        }
        block
            .map(|_| self.draft_heads(&state, &previous, first, weights, output, dice))
            .transpose()
    }

    fn draft_attention(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        ring: &MlxBuffer,
        phases: &MlxBuffer,
        committed: usize,
    ) -> Result<MlxBuffer> {
        let (_, q, block) = self.query_window(layer, &mut linear::ProjectionInput::new(x), phases)?;
        let sinks = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_sinks.weight"))?;
        let output = alloc(
            self.device,
            if self.served.is_some() {
                DType::F32
            } else {
                DType::BF16
            },
            q.shape().to_vec(),
            "DSpark attention",
        )?;
        self.session
            .barrier_between(&[&q, ring, &block, sinks], &[&output, self.invalid]);
        if self.served.is_some() {
            dispatch_deepseek41_dspark_decode(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &q,
                ring,
                &block,
                sinks,
                phases,
                self.invalid,
                &output,
                committed as u32,
            )?;
        } else {
            dispatch_deepseek41_dspark_attention(
                self.session.encoder_mut(),
                self.registry,
                self.device,
                &q,
                ring,
                &block,
                sinks,
                self.invalid,
                &output,
                committed.min(WINDOW) as u32,
            )?;
        }
        #[cfg(test)]
        for (name, view) in [
            ("q", &q),
            ("output", &output),
            ("sinks", sinks),
            ("ring", ring),
        ] {
            trace::hold(&format!("blk.{layer}.{name}"), view)?;
        }
        self.attention_output(layer, &output, phases, &mut None)
    }
}
