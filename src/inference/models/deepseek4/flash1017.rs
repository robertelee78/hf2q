//! Exact Flash-1017 graph. The verifier and executor are shared; each active
//! slot owns its cache, history and cross-layer arena.

mod attention;
mod ced;
mod compressor;
mod draft;
mod draft_heads;
#[cfg(test)]
pub(crate) mod draft_tests;
mod ffn;
mod hc;
mod image;
mod index;
mod joint;
#[cfg(test)]
mod joint_tests;
mod linear;
mod served;
mod steering;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace;

use super::cache::flash1017::{
    arena::{Forward, ForwardArena},
    identity::*,
    storage::Storage,
    Cache, Progress, VerifiedPools,
};
use super::engram::{
    reader::{EngramReader, EngramReaderConfig, ENGRAM_TABLE_NAME},
    MAX_ENGRAM_CHUNK_TOKENS,
};
use super::forward::EmbeddingArena;
use super::forward_support::{alloc, alloc_persistent, LayerScratch};
use super::layer_plan::LayerPlan;
use super::{Deepseek4Config, Deepseek4Model, Deepseek4Variant, Deepseek4Weights};
use crate::inference::glp::{envelope::Envelope, BoundGlp, GlpHookPoint};
use crate::serve::gpu::GpuContext;
use anyhow::{ensure, Context, Result};
use attention::Rotary;
use ced::{Intent, Step};
use draft::GraphWeights;
pub use draft::{Draft, DraftBlock, MainTaps};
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

pub struct Flash1017 {
    cfg: Arc<Deepseek4Config>,
    shape: DeepSeek41Shape,
    weights: Deepseek4Weights,
    served: Option<Served>,
    ctx: GpuContext,
    reader: EngramReader,
    hashes: Vec<u64>,
    arena: ForwardArena,
    cache: Cache,
    extra_slots: Vec<joint::Slot>,
    identity: CacheIdentity,
    glp: Option<BoundGlp>,
    max_rows: usize,
    flash: bool,
}

struct Encode<'a, 'g> {
    session: &'a mut GraphSession<'g>,
    registry: &'a mut KernelRegistry,
    device: &'a MlxDevice,
    cfg: &'a Deepseek4Config,
    weights: GraphWeights<'a>,
    served: Option<&'a Served>,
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
        glp: Option<Envelope>,
    ) -> Result<Self> {
        let gguf = gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME])?;
        Self::load_graph(&gguf, ctx, identity, context, max_rows, glp)
    }

    pub(crate) fn load_dspark(
        gguf: GgufFile,
        companion: &GgufFile,
        ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
        glp: Option<Envelope>,
    ) -> Result<(Self, Draft)> {
        use super::dspark::{DsparkTargetWeights, DsparkWeights};
        let gguf = gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME])?;
        let model = Self::load_graph(&gguf, ctx, identity, context, max_rows, glp)?;
        let device = model.ctx.device().clone();
        let target = DsparkTargetWeights::from_resident(&gguf, &model.weights, device.clone())?;
        let weights = DsparkWeights::load_from_gguf(companion, Arc::new(target), device)?;
        let draft = Draft::new(&model, Arc::new(weights))?;
        ensure!(
            draft.block_size() == 5 && max_rows >= 6,
            "DSpark requires five proposals and six verification rows"
        );
        Ok((model, draft))
    }

    fn load_graph(
        gguf: &GgufFile,
        mut ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
        glp: Option<Envelope>,
    ) -> Result<Self> {
        ensure!(
            identity.glp_sha256.as_ref() == glp.as_ref().map(Envelope::cache_identity),
            "Flash-1017 GLP and cache identity disagree"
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
        ensure!(
            gguf.metadata_string("hf2q.quantization.profile")
                == Some(crate::convert::quant_selector::Deepseek41Profile::Lossless.name()),
            "V4.1 full forward requires lossless weights"
        );
        let cfg = Arc::new(Deepseek4Config::from_gguf(gguf)?);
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
            .map(|envelope| {
                ensure!(
                    cfg.hidden_size == 5120 && cfg.num_hidden_layers == 40,
                    "Flash-1017 GLP requires the full checkpoint geometry"
                );
                let bound = envelope.bind_flash1017(ctx.device())?;
                tracing::info!(
                    hook = bound.vector.hook_point.as_str(),
                    mode = ?bound.mode(),
                    alpha = bound.alpha,
                    layers = ?bound.vector.layers.keys(),
                    cache_identity = %hex::encode(identity.glp_sha256.expect("checked GLP key")),
                    "bound Flash-1017 GLP"
                );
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
            gguf,
            EngramReaderConfig {
                max_selected_rows,
                workers: max_selected_rows.min(4),
                ..Default::default()
            },
        )?;
        let device = ctx.device();
        let arena = ForwardArena::allocate(device, &cfg, max_rows, context)?;
        let cache = Cache::allocate(device, cfg.clone(), context, identity)?;
        let mut weights = Deepseek4Weights::load_flash1017(gguf, &cfg, device.clone())?;
        if served && matches!(shape, DeepSeek41Shape::Main) {
            weights.compact_served(cfg.layer_plans.len())?;
        }
        let served = served
            .then(|| Served::load(&cfg, &weights, &mut ctx))
            .transpose()?;
        Ok(Self {
            cfg,
            served,
            shape,
            weights,
            ctx,
            reader,
            hashes: vec![0; max_selected_rows],
            arena,
            cache,
            extra_slots: Vec::new(),
            identity,
            glp,
            max_rows,
            flash: identity.flash_attention,
        })
    }

    pub fn cache(&mut self) -> &mut Cache {
        &mut self.cache
    }

    /// A single token uses the same layer loop and cache as a matrix append.
    /// Publish neither hashes nor cursors until all GPU work has completed.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<MlxBuffer> {
        self.forward_vision(tokens, &[])
    }

    pub(crate) fn forward_vision(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
    ) -> Result<MlxBuffer> {
        ensure!(!self.identity.has_draft(), "DSpark requires target capture");
        self.forward_inner(tokens, images, None, Step::All, None)?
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
            .forward_inner(tokens, images, Some(&taps), Step::All, None)?
            .context("missing verification logits")?;
        Ok((logits, taps))
    }

    pub(crate) fn verify_block(
        &mut self,
        tokens: &[u32],
    ) -> Result<(MlxBuffer, MainTaps, VerifiedPools)> {
        ensure!(
            tokens.len() <= ced::WINDOW,
            "verification exceeds attention ring"
        );
        let taps = MainTaps::allocate(self, tokens.len())?;
        let mut pools = VerifiedPools::new();
        let logits = self
            .forward_inner(
                tokens,
                &[],
                Some(&taps),
                Step::All,
                (tokens.len() > 1).then_some(&mut pools),
            )?
            .context("missing verification logits")?;
        Ok((logits, taps, pools))
    }

    pub(crate) fn prompt_chunk(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
        remaining: usize,
        draft: Option<&Draft>,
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
        let logits = self.forward_inner(tokens, images, taps.as_ref(), step, None)?;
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
    ) -> Result<Option<MlxBuffer>> {
        let rows = tokens.len();
        let start = self.cache.position();
        ensure!(
            step != Step::All || self.cache.progress().decoder == start,
            "decode or verify on stale V4.1 decoder"
        );
        let mut pass = self.arena.begin_forward(start, rows)?;
        pass.verified = verified;
        let cfg = &self.cfg;
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        let hashes = &mut self.hashes[..extra.engram.output_len(rows)?];
        let (executor, registry) = self.ctx.split();
        let device = executor.device();
        let image = ImageRows::prepare(device, &self.weights, self.shape, &self.cache, tokens, images)?;
        let text_mask = image.as_ref().map(|input| &input.mask);
        #[cfg(test)]
        if !images.is_empty() {
            trace::image_mask(device, rows, text_mask)?;
        }
        let rotary = Rotary::for_forward(device, cfg, start, rows, self.served.is_some())?;
        let tail = step.tail(&rotary, rows)?;
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut logits = None;
        self.cache.append(
            tokens,
            image.as_ref().map(|input| input.text.as_slice()),
            Progress {
                decoder: step.decoder(&self.cache, start + rows),
                draft: self.cache.progress().draft,
            },
            hashes,
            |storage, start, hashes| {
                let prefetch = self.reader.prefetch(hashes)?;
                let mut session = executor
                    .begin()
                    .map(crate::inference::native_observation::session)?;
                let mut graph = Encode {
                    session: &mut session,
                    registry,
                    device,
                    cfg,
                    weights: GraphWeights::Target(&self.weights),
                    served: self.served.as_ref(),
                    floor: None,
                    shape: self.shape,
                    start,
                    rows,
                    invalid: &invalid,
                    rotary: &rotary,
                };
                #[cfg(test)]
                if step == Step::Slice {
                    graph.floor = Some(start);
                    pass.replay_committed = true;
                }
                let encoded = (|| {
                    graph.prepare_phases(&rotary, start)?;
                    let state = graph.embed_target(tokens, image.as_ref())?;
                    let selected = prefetch.wait()?;
                    let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
                    graph.layers(
                        storage,
                        &mut pass,
                        state,
                        selected,
                        width,
                        self.flash,
                        self.glp.as_ref(),
                        taps,
                        text_mask,
                        step,
                        tail.as_ref(),
                    )
                })();
                // Settle even a partially encoded pass before allowing rollback.
                session.finish()?;
                let result = encoded?;
                ensure!(
                    invalid.as_slice::<u32>()?[0] == 0,
                    "invalid V4.1 activation, route or attention"
                );
                logits = result;
                Ok(())
            },
        )?;
        Ok(logits)
    }
}

impl<'a> Encode<'a, '_> {
    fn embed(&mut self, tokens: &[u32]) -> Result<MlxBuffer> {
        let embedding = self.weights.raw_matrix_ref("token_embd.weight")?;
        let hidden = self.shape.hidden_dim();
        let mut ids = alloc(self.device, DType::U32, vec![self.rows], "token IDs")?;
        ids.as_mut_slice::<u32>()?.copy_from_slice(tokens);
        let arena = EmbeddingArena {
            ids,
            gathered: alloc(
                self.device,
                DType::F32,
                vec![self.rows, 1, hidden],
                "gathered embeddings",
            )?,
            state: alloc(
                self.device,
                DType::F32,
                vec![self.rows, 4, hidden],
                "HC embeddings",
            )?,
        };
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
        Ok(arena.state)
    }

    #[allow(clippy::too_many_arguments)]
    fn layers(
        &mut self,
        storage: &Storage,
        pass: &mut Forward<'_>,
        mut state: MlxBuffer,
        selected: &[half::bf16],
        width: usize,
        flash: bool,
        glp: Option<&BoundGlp>,
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
        step: Step,
        tail: Option<&'a Rotary>,
    ) -> Result<Option<MlxBuffer>> {
        let mut cropped = None;
        let mut scratch = MlxBufferPool::new();
        for layer in 0..self.cfg.layer_plans.len() {
            if matches!(step, Step::Encode | Step::Replay)
                && self.served.is_some_and(|s| layer == s.split)
            {
                self.compress_split(layer, storage, pass, &state)?;
                if step == Step::Encode {
                    return Ok(None);
                }
                cropped = ced::tail_mask(text_mask, self.rows)?;
                state = self.replay_tail(pass, &state, tail.context("missing CED phases")?)?;
            }
            state = self.layer(
                layer,
                &mut scratch,
                storage,
                pass,
                state,
                selected,
                width,
                flash,
                glp,
                taps,
                cropped.as_ref().or(text_mask),
            )?;
        }
        #[cfg(test)]
        if step == Step::Slice {
            return Ok(None);
        }
        self.logits(&state, pass, step).map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        layer: usize,
        scratch: &mut MlxBufferPool,
        storage: &Storage,
        pass: &mut Forward<'_>,
        input: MlxBuffer,
        selected: &[half::bf16],
        width: usize,
        flash: bool,
        glp: Option<&BoundGlp>,
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
    ) -> Result<MlxBuffer> {
        let plan = &self.cfg.layer_plans[layer];
        // Verification owns its pending projections outside layer scratch.
        // Only B3 holds immutable views until the whole submission finishes.
        let recycle = self.served.is_some();
        #[cfg(test)]
        let recycle = recycle && !trace::capturing();
        let _layer = recycle.then(|| LayerScratch::enter(scratch));
        let injected;
        let mut state = &input;
        if let LayerPlan::Flash1017 {
            engram_slot: Some(slot),
            ..
        } = *plan
        {
            let mut gathered = alloc_persistent(
                self.device,
                DType::BF16,
                vec![self.rows, width],
                "Engram layer rows",
            )?;
            let per_token = selected.len() / self.rows;
            for (dest, token) in gathered
                .as_mut_slice::<u16>()?
                .chunks_exact_mut(width)
                .zip(selected.chunks_exact(per_token))
            {
                dest.copy_from_slice(
                    token[slot * width..(slot + 1) * width].reinterpret_cast(),
                );
            }
            injected = self.inject_engram(layer, state, &gathered, text_mask)?;
            state = &injected;
        }
        if let Some(taps) = taps {
            taps.record(self, layer, state)?;
        }
        #[cfg(test)]
        trace::hold(&format!("blk.{layer}.residual_in"), state)?;
        let (x, post, comb) = pass.attention_pre_mix(layer, |prev, next| {
            self.hc_pre(layer, "attn", state, prev, next)
        })?;
        let buffers = storage.layer(layer, self.start + self.rows)?;
        let y = self
            .attention(layer, &x, pass, &buffers, flash)
            .with_context(|| format!("V4.1 attention at layer {layer}"))?;
        let state = self.hc_post(state, &y, &post, &comb)?;
        #[cfg(test)]
        trace::hold(&format!("blk.{layer}.residual_mid"), &state)?;
        let (x, post, comb) = pass.ffn_pre_mix(layer, |prev, next| {
            self.hc_pre(layer, "ffn", &state, prev, next)
        })?;
        let y = self
            .ffn(layer, &x, text_mask)
            .with_context(|| format!("V4.1 FFN at layer {layer}"))?;
        self.steer(layer, glp, GlpHookPoint::FfnOutPreResidual, &y)?;
        #[cfg(test)]
        trace::hold(&format!("blk.{layer}.ffn"), &y)?;
        // Attention has consumed the old residual. Only this lane's own
        // embedding (or CED tail view) carries state across layer boundaries.
        let state = if recycle {
            self.hc_post_into(&state, &y, &post, &comb, &input)?;
            self.session.barrier();
            input
        } else {
            self.hc_post(&state, &y, &post, &comb)?
        };
        self.steer(layer, glp, GlpHookPoint::ResidualStreamPostLayer, &state)?;
        #[cfg(test)]
        trace::hold(&format!("blk.{layer}.residual_out"), &state)?;
        Ok(state)
    }
}
