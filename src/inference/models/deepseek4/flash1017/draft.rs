//! DSpark forward_spec. Only confirmed main features enter the three windows;
//! block KV dies with the dispatch. Verification and acceptance are separate.
use super::super::dspark::{DsparkStorage, DsparkWeights};
use super::super::forward_support::{alloc_host_input, alloc_persistent};
use super::super::residency::{MatvecKernels, RawMatrixRef};
use super::*;
use mlx_native::ops::deepseek41_attention::dispatch_deepseek41_dspark_attention;
use mlx_native::ops::feature_concat::dispatch_feature_concat_f32;
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy;

const WINDOW: usize = 128;
const DIM: usize = 512;
const STAGES: usize = 3;

#[derive(Clone, Copy)]
pub(super) enum GraphWeights<'a> {
    Target(&'a Deepseek4Weights),
    Draft(&'a DsparkWeights),
}

impl<'a> GraphWeights<'a> {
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

/// Owned concatenation of the last three post-Engram attention inputs.
/// The owning slot and absolute positions are carried through chunk slicing.
pub struct MainTaps {
    slot: Arc<Deepseek4Config>,
    start: usize,
    values: MlxBuffer,
    mean: MlxBuffer,
}

impl MainTaps {
    pub(super) fn allocate(model: &Flash1017, rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ENGRAM_CHUNK_TOKENS).contains(&rows),
            "invalid tap length"
        );
        let device = model.ctx.device();
        let width = model.shape.hidden_dim() * STAGES;
        let mut mean = alloc_host_input(device, DType::F32, vec![rows, 4], "HC mean")?;
        mean.as_mut_slice::<f32>()?.fill(0.25);
        Ok(Self {
            slot: model.cfg.clone(),
            start: model.cache.position(),
            values: alloc_persistent(device, DType::F32, vec![rows, width], "DSpark main inputs")?,
            mean,
        })
    }

    pub(super) fn record(
        &self,
        graph: &mut Encode<'_, '_>,
        layer: usize,
        state: &MlxBuffer,
    ) -> Result<()> {
        let Some(index) = layer.checked_sub(self.slot.layer_plans.len() - STAGES) else {
            return Ok(());
        };
        let mean = graph.collapse(state, &self.mean)?;
        let hidden = graph.shape.hidden_dim();
        graph.session.barrier_between(&[&mean], &[&self.values]);
        dispatch_feature_concat_f32(
            graph.session.encoder_mut(),
            graph.registry,
            graph.device.metal_device(),
            &mean,
            &self.values,
            graph.rows.try_into()?,
            hidden as u32,
            (index * hidden) as u32,
            (STAGES * hidden) as u32,
        )?;
        Ok(())
    }
}

pub struct DraftBlock {
    /// Seed followed by the greedy Markov-conditioned tokens.
    pub ids: MlxBuffer,
    pub logits: MlxBuffer,
    pub confidence: MlxBuffer,
}

pub struct Draft {
    slot: Arc<Deepseek4Config>,
    weights: Arc<DsparkWeights>,
    shape: DeepSeek41Shape,
    rings: [MlxBuffer; STAGES],
    position: Option<usize>,
}

impl Draft {
    /// The caller authenticates the companion against this target publication.
    pub fn new(model: &Flash1017, weights: Arc<DsparkWeights>) -> Result<Self> {
        let cfg = weights.config();
        let shape = match model.shape {
            DeepSeek41Shape::Main => DeepSeek41Shape::Dspark,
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
        Ok(Self {
            slot: model.cfg.clone(),
            weights,
            shape,
            rings: [ring()?, ring()?, ring()?],
            position: Some(0),
        })
    }

    /// Seed with a prompt prefix at zero. Subsequent calls advance one main
    /// token, not one draft block. A failed submission invalidates the rings.
    pub fn forward(
        &mut self,
        model: &mut Flash1017,
        taps: &MainTaps,
        rows: std::ops::Range<usize>,
        first: u32,
    ) -> Result<Option<DraftBlock>> {
        let start = self.position.context("discard failed DSpark state")?;
        let cfg = self.weights.config();
        ensure!(
            Arc::ptr_eq(&self.slot, &model.cfg) && Arc::ptr_eq(&self.slot, &taps.slot),
            "foreign DSpark slot"
        );
        ensure!(
            !rows.is_empty()
                && rows.end <= taps.values.shape()[0]
                && taps.start + rows.start == start
                && (start == 0 || rows.len() == 1)
                && taps.start + rows.end <= model.cache.position(),
            "noncontiguous DSpark main input"
        );
        let end = start + rows.len();
        ensure!(
            (first as usize) < cfg.vocab_size
                && end <= cfg.context_length
                && (start == 0 || end + cfg.block_size <= cfg.context_length),
            "DSpark seed or context out of range"
        );
        let width = taps.values.shape()[1];
        let features = taps
            .values
            .slice_view((rows.start * width * 4) as u64, rows.len() * width)
            .with_shape(vec![rows.len(), width])?;
        let (executor, registry) = model.ctx.split();
        let device = executor.device();
        let rotary = Rotary::new(device, &self.slot, start, rows.len())?;
        let block = (start != 0)
            .then(|| Rotary::new(device, &self.slot, end, cfg.block_size))
            .transpose()?;
        let invalid = device.alloc_buffer(4, DType::U32, vec![1])?;
        let mut session = executor
            .begin()
            .map(crate::inference::native_observation::session)?;
        self.position = None;
        let mut graph = Encode {
            session: &mut session,
            registry,
            device,
            cfg: &self.slot,
            weights: GraphWeights::Draft(&self.weights),
            shape: self.shape,
            start,
            rows: rows.len(),
            invalid: &invalid,
            rotary: &rotary,
        };
        let encoded =
            graph.draft_stages(&features, first, &self.weights, &self.rings, block.as_ref());
        session.finish()?;
        let result = encoded?;
        ensure!(
            invalid.as_slice::<u32>()?[0] == 0,
            "invalid DSpark activation, route or attention"
        );
        if let Some(output) = &result {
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
        self.position = Some(end);
        Ok(result)
    }
}

impl Encode<'_, '_> {
    fn draft_stages(
        &mut self,
        features: &MlxBuffer,
        first: u32,
        weights: &DsparkWeights,
        rings: &[MlxBuffer; STAGES],
        block: Option<&Rotary>,
    ) -> Result<Option<DraftBlock>> {
        let cfg = weights.config();
        let projection = self.linear(features, "fc.weight", true, true)?;
        let main = self.norm(&projection, "enc.output_norm.weight")?;
        let main_rows = self.rows;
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
            self.rows = main_rows;
            #[cfg(test)]
            let kv = trace::main_kv(layer, || self.window(layer, &main, &self.rotary.base))?;
            #[cfg(not(test))]
            let kv = self.window(layer, &main, &self.rotary.base)?;
            let keep = main_rows.min(WINDOW);
            let skip = main_rows - keep;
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
            self.rows = cfg.block_size;
            if let Some(block) = block {
                let (x, post, comb) = self.hc_pre(layer, "attn", &state, &previous, &next)?;
                let y = self.draft_attention(layer, &x, ring, &block.base)?;
                state = self.hc_post(&state, &y, &post, &comb)?;
                let (x, post, comb) = self.hc_pre(layer, "ffn", &state, &next, &previous)?;
                let y = self.ffn(layer, &x, None)?;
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
            .map(|_| self.draft_heads(&state, &previous, first, weights))
            .transpose()
    }

    fn draft_attention(
        &mut self,
        layer: usize,
        x: &MlxBuffer,
        ring: &MlxBuffer,
        phases: &MlxBuffer,
    ) -> Result<MlxBuffer> {
        let (_, q) = self.query(layer, x, phases)?;
        let block = self.window(layer, x, phases)?;
        let sinks = self
            .weights
            .f32_state(&format!("blk.{layer}.attn_sinks.weight"))?;
        let output = alloc(
            self.device,
            DType::BF16,
            q.shape().to_vec(),
            "DSpark attention",
        )?;
        self.session
            .barrier_between(&[&q, ring, &block, sinks], &[&output, self.invalid]);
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
            (self.start + 1).min(WINDOW) as u32,
        )?;
        #[cfg(test)]
        for (name, view) in [
            ("q", &q),
            ("output", &output),
            ("sinks", sinks),
            ("ring", ring),
        ] {
            trace::hold(&format!("blk.{layer}.{name}"), view)?;
        }
        self.attention_output(layer, &output, phases)
    }
}
