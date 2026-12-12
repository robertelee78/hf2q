//! Exact Flash-1017 graph. The verifier and executor are shared; each active
//! slot owns its cache, history and cross-layer arena.

mod attention;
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
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace;

use super::cache::flash1017::{
    arena::{Forward, ForwardArena},
    identity::*,
    storage::Storage,
    Cache, Progress,
};
use super::engram::{
    reader::{EngramReader, EngramReaderConfig, ENGRAM_TABLE_NAME},
    MAX_ENGRAM_CHUNK_TOKENS,
};
use super::forward::EmbeddingArena;
use super::forward_support::alloc;
use super::layer_plan::LayerPlan;
use super::{Deepseek4Config, Deepseek4Model, Deepseek4Variant, Deepseek4Weights};
use crate::serve::gpu::GpuContext;
use anyhow::{ensure, Context, Result};
use attention::Rotary;
use draft::GraphWeights;
pub use draft::{Draft, DraftBlock, MainTaps};
use half::slice::HalfFloatSliceExt;
use image::ImageRows;
pub(crate) use image::ImageSpan;
use mlx_native::gguf::GgufFile;
use mlx_native::graph::GraphSession;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_activation_quant::DeepSeek41ActivationFormat;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::sync::Arc;

pub struct Flash1017 {
    cfg: Arc<Deepseek4Config>,
    shape: DeepSeek41Shape,
    weights: Deepseek4Weights,
    ctx: GpuContext,
    reader: EngramReader,
    hashes: Vec<u64>,
    arena: ForwardArena,
    cache: Cache,
    extra_slots: Vec<joint::Slot>,
    identity: CacheIdentity,
    max_rows: usize,
    flash: bool,
}

struct Encode<'a, 'g> {
    session: &'a mut GraphSession<'g>,
    registry: &'a mut KernelRegistry,
    device: &'a MlxDevice,
    cfg: &'a Deepseek4Config,
    weights: GraphWeights<'a>,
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
    ) -> Result<Self> {
        let gguf = gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME])?;
        Self::load_graph(&gguf, ctx, identity, context, max_rows)
    }

    pub(crate) fn load_dspark(
        gguf: GgufFile,
        companion: &GgufFile,
        ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
    ) -> Result<(Self, Draft)> {
        use super::dspark::{DsparkTargetWeights, DsparkWeights};
        let gguf = gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME])?;
        let model = Self::load_graph(&gguf, ctx, identity, context, max_rows)?;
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
        ctx: GpuContext,
        identity: CacheIdentity,
        context: usize,
        max_rows: usize,
    ) -> Result<Self> {
        ensure!(
            identity.replay == ReplayPolicy::Exact
                && identity.attention == AttentionPrecision::Bf16
                && identity.output_head == OutputHead::AsLoaded
                && matches!(
                    identity.draft,
                    DraftPolicy::Disabled
                        | DraftPolicy::Dspark {
                            exact_rows: true,
                            adaptive: false,
                            depth: 1..=5,
                            ..
                        }
                ),
            "V4.1 full forward requires exact BF16 execution"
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
        let weights = Deepseek4Weights::load_flash1017(gguf, &cfg, device.clone())?;
        Ok(Self {
            cfg,
            shape,
            weights,
            ctx,
            reader,
            hashes: vec![0; max_selected_rows],
            arena,
            cache,
            extra_slots: Vec::new(),
            identity,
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
        self.forward_inner(tokens, images, None)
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
        let logits = self.forward_inner(tokens, images, Some(&taps))?;
        Ok((logits, taps))
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        images: &[ImageSpan],
        taps: Option<&MainTaps>,
    ) -> Result<MlxBuffer> {
        let rows = tokens.len();
        let start = self.cache.position();
        let mut pass = self.arena.begin_forward(start, rows)?;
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
        let rotary = Rotary::new(device, cfg, start, rows)?;
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut logits = None;
        self.cache.append(
            tokens,
            image.as_ref().map(|input| input.text.as_slice()),
            Progress {
                decoder: start + rows,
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
                    shape: self.shape,
                    start,
                    rows,
                    invalid: &invalid,
                    rotary: &rotary,
                };
                let encoded = (|| {
                    let state = graph.embed_target(tokens, image.as_ref())?;
                    let selected = prefetch.wait()?;
                    let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
                    graph.layers(
                        storage, &mut pass, state, selected, width, self.flash, taps, text_mask,
                    )
                })();
                // Settle even a partially encoded pass before allowing rollback.
                session.finish()?;
                let result = encoded?;
                ensure!(
                    invalid.as_slice::<u32>()?[0] == 0,
                    "invalid V4.1 activation, route or attention"
                );
                logits = Some(result);
                Ok(())
            },
        )?;
        logits.context("V4.1 append produced no logits")
    }
}

impl Encode<'_, '_> {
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
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
    ) -> Result<MlxBuffer> {
        for layer in 0..self.cfg.layer_plans.len() {
            state = self.layer(
                layer, storage, pass, state, selected, width, flash, taps, text_mask,
            )?;
        }
        self.forward_logits(&state, pass.head_pre_mix()?)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        layer: usize,
        storage: &Storage,
        pass: &mut Forward<'_>,
        mut state: MlxBuffer,
        selected: &[half::bf16],
        width: usize,
        flash: bool,
        taps: Option<&MainTaps>,
        text_mask: Option<&MlxBuffer>,
    ) -> Result<MlxBuffer> {
        let plan = &self.cfg.layer_plans[layer];
        if let LayerPlan::Flash1017 {
            engram_slot: Some(slot),
            ..
        } = *plan
        {
            let mut gathered = alloc(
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
            state = self.inject_engram(layer, &state, &gathered, text_mask)?;
        }
        if let Some(taps) = taps {
            taps.record(self, layer, &state)?;
        }
        #[cfg(test)]
        trace::hold(&format!("blk.{layer}.residual_in"), &state)?;
        let (x, post, comb) = pass.attention_pre_mix(layer, |prev, next| {
            self.hc_pre(layer, "attn", &state, prev, next)
        })?;
        let buffers = storage.layer(layer, self.start + self.rows)?;
        let y = self
            .attention(layer, &x, pass, &buffers, flash)
            .with_context(|| format!("V4.1 attention at layer {layer}"))?;
        state = self.hc_post(&state, &y, &post, &comb)?;
        let (x, post, comb) = pass.ffn_pre_mix(layer, |prev, next| {
            self.hc_pre(layer, "ffn", &state, prev, next)
        })?;
        let y = self
            .ffn(layer, &x, text_mask)
            .with_context(|| format!("V4.1 FFN at layer {layer}"))?;
        state = self.hc_post(&state, &y, &post, &comb)?;
        #[cfg(test)]
        trace::hold(&format!("blk.{layer}.residual_out"), &state)?;
        Ok(state)
    }
}
