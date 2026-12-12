//! Native DeepSeek-V4 model ownership and load boundary.

use anyhow::{Context, Result};
use mlx_native::gguf::GgufFile;

use crate::serve::gpu::GpuContext;

use super::cache::{CacheError, Deepseek4Cache, Deepseek4CachePlan};
use super::{Deepseek4Config, Deepseek4Weights};

/// Architecture-specific weights, configuration, and Metal execution state.
///
/// Cache allocation is deliberately request-sized instead of eagerly using
/// the checkpoint's one-million-token maximum.
pub struct Deepseek4Model {
    pub cfg: Deepseek4Config,
    pub weights: Deepseek4Weights,
    pub ctx: GpuContext,
    /// ADR-053: optional GLP runtime steering. When bound, each steered
    /// layer's post-layer HC state (`[rows, 4, hidden]`) is projected
    /// per-stream (one direction per stream index) after the FFN's
    /// `dispatch_hc_post` expand. Off unless `--glp`/`--gcd` bound one.
    pub glp: Option<crate::inference::glp::BoundGlp>,
    /// ADR-059: optional `compressed_kv` graft bank (the qwen35/gemma4
    /// `kv_graft` pattern). Bound at the serving loader after
    /// `validate_graft_for_model`; the splice plants fabricated rows into
    /// the reserved leading positions of every covered layer's compressed
    /// region at cache allocation (`plant_compressed_graft`). None by
    /// default.
    pub kv_graft: Option<crate::inference::graft::BoundGraft>,
    /// Why this artifact's matrix storage cannot use joint decode, or `None`
    /// when every batched product has a proven-exact route.
    pub(super) joint_route_unproven: Option<String>,
    /// `HF2Q_DEEPSEEK_TAIL_ROWS_STEP`, read once at load (default on): run
    /// token-wise prompt work as exact rows steps.
    pub(super) tail_rows_step: super::rows_step::TailRowsStep,
    /// How joint decode encodes the cache-dependent attention cores
    /// (`HF2Q_DEEPSEEK_BATCHED_ATTN_CORES`, read once at load, default
    /// batched).
    pub(super) attn_cores: super::joint_decode_rows::AttnCores,
    /// The three default-on routes as resolved at load, with their sources.
    routes: super::route_defaults::DefaultRoutes,
}

/// Parsed configuration and route defaults bound to the same GGUF that will
/// supply the weights. Preparation neither reads tensor payloads nor creates
/// Metal state.
pub(crate) struct PreparedDeepseek4Model<'g> {
    gguf: &'g GgufFile,
    cfg: Deepseek4Config,
    routes: super::route_defaults::DefaultRoutes,
}

impl PreparedDeepseek4Model<'_> {
    pub(crate) fn config(&self) -> &Deepseek4Config {
        &self.cfg
    }

    /// Validate the exact verifier catalog and map its weights on the supplied
    /// context's device, retaining that exact context for model execution.
    pub(crate) fn map(self, ctx: GpuContext) -> Result<Deepseek4Model> {
        let Self { gguf, cfg, routes } = self;
        let mut weights = Deepseek4Weights::load_from_gguf(gguf, &cfg, ctx.device().clone())
            .context("Deepseek4Weights::load_from_gguf")?;
        weights.set_matvec_kernels(routes.matvec.value);
        let joint_route_unproven = super::joint_decode_routes::unproven_joint_route(&cfg, &weights);
        let model = Deepseek4Model {
            cfg,
            weights,
            ctx,
            glp: None,
            kv_graft: None,
            joint_route_unproven,
            tail_rows_step: routes.tail_rows_step.value,
            attn_cores: routes.attn_cores.value,
            routes,
        };
        routes.log(model.joint_decode_unavailable_reason().as_deref());
        Ok(model)
    }
}

impl Deepseek4Model {
    /// The bound graft's splice length — the reserved leading compressed
    /// rows per covered layer. Zero = ungrafted.
    pub fn kv_graft_len(&self) -> usize {
        self.kv_graft
            .as_ref()
            .map_or(0, |graft| graft.n_slots() as usize)
    }

    /// The graft's footprint in usable context tokens: `n_slots` rows of
    /// the binding (max-ratio) layer's compressed region are reserved, so
    /// every covered layer loses `n_slots * ratio` tokens of real-history
    /// capacity. Zero = ungrafted.
    pub fn compressed_graft_token_footprint(&self) -> usize {
        let Some(graft) = self.kv_graft.as_ref() else {
            return 0;
        };
        let Some(max_ratio) = self
            .cfg
            .compress_ratios
            .iter()
            .filter(|ratio| **ratio != 0)
            .copied()
            .max()
        else {
            return 0;
        };
        graft.n_slots() as usize * max_ratio as usize
    }
}

impl Deepseek4Model {
    /// Parse and validate the complete verifier artifact before returning a
    /// runnable model bundle. DSpark draft tensors are rejected by the exact
    /// verifier catalog and belong in their own artifact.
    pub fn load_from_gguf(gguf: &GgufFile) -> Result<Self> {
        let prepared = Self::prepare_from_gguf(gguf)?;
        let ctx = GpuContext::new()
            .map_err(|source| anyhow::anyhow!("DeepSeek-V4 Metal initialization: {source}"))?;
        prepared.map(ctx)
    }

    /// Validate architecture metadata and resolve route defaults before device
    /// creation, retaining the borrowed GGUF for mapping on a caller's context.
    pub(crate) fn prepare_from_gguf(gguf: &GgufFile) -> Result<PreparedDeepseek4Model<'_>> {
        let cfg = Deepseek4Config::from_gguf(gguf).context("Deepseek4Config::from_gguf")?;
        anyhow::ensure!(
            matches!(cfg.variant, super::Deepseek4Variant::V4Flash0731),
            "DeepSeek-V4.1 graph is not admitted; refusing the 0731 execution path"
        );
        // An invalid switch refuses the load before any device allocation.
        let routes = super::route_defaults::DefaultRoutes::from_env()?;
        Ok(PreparedDeepseek4Model { gguf, cfg, routes })
    }

    /// The default-on routes resolved at load, each with its source (load
    /// banner, `/hf2q/v1/runtime`).
    pub(crate) fn default_route_audit(
        &self,
    ) -> Vec<crate::inference::models::route_default::RouteAudit> {
        self.routes.audit()
    }

    /// Parse only the strict architecture metadata without allocating Metal
    /// buffers. Callers use this for admission control and progress sizing.
    pub fn load_config_only(gguf: &GgufFile) -> Result<Deepseek4Config> {
        Deepseek4Config::from_gguf(gguf)
    }

    /// Plan a cache without allocating it, for request admission control.
    pub fn cache_plan(&self, context_length: usize) -> Result<Deepseek4CachePlan, CacheError> {
        Deepseek4CachePlan::for_context(&self.cfg, context_length)
    }

    /// Allocate a coherent cache on the same Metal device and residency set
    /// that own the model weights.
    pub fn allocate_cache(&self, context_length: usize) -> Result<Deepseek4Cache, CacheError> {
        let plan = self.cache_plan(context_length)?;
        Deepseek4Cache::allocate(&plan, self.ctx.device().clone())
    }

    /// Reserve a full logical cache whose append-only KV rows are committed
    /// on first write. Used by multi-agent slots so logical context capacity
    /// is independent from aggregate physical residency.
    pub fn allocate_logical_cache(
        &self,
        context_length: usize,
    ) -> Result<Deepseek4Cache, CacheError> {
        let plan = self.cache_plan(context_length)?;
        Deepseek4Cache::allocate_logical(&plan, self.ctx.device().clone())
    }
}
