//! Profile-qualified DeepSeek-V4.1 serving.
//! Explicit execution profile, optional generation-bound vision and slot-local DSpark.

mod artifact;
mod g6;
mod generate;
mod policy;
mod routes;
#[cfg(test)]
mod teacher;
pub(super) mod vision;
mod vision_admission;

pub(super) use generate::{generate_once, generate_stream, Block, Decode, JointSpec, RequestActivity};
pub(in crate::serve) use artifact::Request;
pub(in crate::serve) use vision_admission::check_projector;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxDevice};
use tokenizers::Tokenizer;

use super::engine::{EngineMode, LoadOptions};
use super::engine_error::EngineRequestError;
use crate::convert::quant_selector::Deepseek41Profile;
use crate::core::provenance;
use crate::inference::gguf_storage;
use crate::inference::models::deepseek4::{
    cache::flash1017::prefix::{Execution, PrefixSession},
    resource_admission::{CapacitySnapshot, ResourcePlan, ScratchBasis, SharedKvPlan},
    Deepseek4Config, ARCH_DEEPSEEK41,
};
use crate::serve::{
    deepseek_encoding::DeepseekEncoding,
    gpu::GpuContext,
    load_info::{
        self, ArchFamily, ChatTemplateSource, LoadInfo, LoadInfoBuilder, MoeShape, TokenizerSource,
    },
    load_resource_admission::{self, ServingAdmission},
};

/// The same retained-generation selection serves descriptors, manifests and
/// canonical first shards. Static GLP admission never maps weight tensors.
pub(crate) fn glp_target(
    path: &Path,
) -> Result<crate::inference::glp::flash1017::VerifiedTarget> {
    let gguf = gguf_storage::open(path).context("open Flash-1214 GLP target headers")?;
    let cfg = Deepseek4Config::from_gguf(&gguf)?;
    ensure!(
        gguf.metadata_string("general.architecture") == Some(ARCH_DEEPSEEK41)
            && cfg.num_hidden_layers == 40 && cfg.hidden_size == 5120
            && cfg.hyper_connection_count == 4,
        "GLP auto selection requires the full Flash-1214 checkpoint geometry"
    );
    crate::inference::glp::flash1017::VerifiedTarget::new(&gguf)
}

/// Whether this host would draft, and has no drafter for the model yet.
pub(crate) fn wants_drafter(gguf: &GgufFile, first_shard: &Path) -> bool {
    std::env::var_os("HF2Q_DEEPSEEK41_SPECULATION").is_none_or(|v| v != "off")
        && g6::Gpu::expected().served
        && artifact::find_drafter(gguf, first_shard).is_none()
}

/// Check the reservation before HTTP stream gates and again at worker
/// admission. A one-slot draft still uses the configured inflight policy.
pub(super) fn check_inflight_context(
    context: usize,
    prompt: usize,
    completion: usize,
) -> Result<(), EngineRequestError> {
    let needed = prompt.saturating_add(completion);
    if needed > context {
        return Err(EngineRequestError::context_overflow(
            context,
            needed,
            format!("DeepSeek-V4.1 prompt + completion exceeds per-slot context {context}"),
        ));
    }
    Ok(())
}

#[test]
fn inflight_completion_must_fit_before_admission() {
    check_inflight_context(8192, 656, 7536).unwrap();
    for (budget, expected) in [(7537, 8193), (8192, 8848), (usize::MAX, usize::MAX)] {
        assert!(matches!(
            check_inflight_context(8192, 656, budget),
            Err(EngineRequestError::ContextOverflow {
                context_limit: 8192,
                needed,
                ..
            }) if needed == expected
        ));
    }
}

// Prompt images can span several GiB. Bound each synchronous disk operation
// separately from the per-chunk Metal leases. A failed cache write is a miss
// on restart, not a failed completion; an expired worker lease stays fatal.
pub(super) const PROMPT_IO_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) fn save_prompt(
    supervisor: &super::engine_supervisor::EngineSupervisor,
    save: impl FnOnce() -> Result<()>,
) -> Result<()> {
    supervisor.run("deepseek41_prompt_save", PROMPT_IO_TIMEOUT, || {
        if let Err(error) = save() {
            tracing::warn!(%error, "DeepSeek-V4.1 prompt checkpoint not saved");
        }
        Ok(())
    })
}

pub struct Deepseek41LoadedModel {
    pub session: PrefixSession,
    plain_cost: Option<policy::PlainCost>,
    routes: routes::Routes,
    pub(super) draft: Option<crate::inference::models::deepseek4::flash1017::Draft>,
    pub(in crate::serve::api) vision: Option<crate::inference::vision::deepseek41::VisionEncoder>,
    vision_projector: Option<load_info::VisionProjector>,
    pub device: MlxDevice,
    pub cfg: Deepseek4Config,
    pub tokenizer: Tokenizer,
    pub eos_token_ids: Vec<u32>,
    pub model_id: String,
    pub model_path: PathBuf,
    pub context_length: Option<usize>,
    pub chat_template: String,
    pub provenance: provenance::Provenance,
    pub load_duration: Duration,
    pub quant_type: Option<String>,
    kv: SharedKvPlan,
    on_disk_bytes: u64,
    resident_weight_bytes: u64,
}

/// `info` runs this same header contract and reports L4 separately. No Metal
/// context, cache, reader, tensor mapping or model fingerprint is constructed.
pub(crate) fn preflight(
    gguf: &GgufFile,
    path: &Path,
    context: u32,
    mmproj: Option<&Path>,
) -> Result<artifact::Prepared> {
    artifact::inspect(gguf, path, Some(context), mmproj, g6::Gpu::expected())
}

/// Weights a load of `path` will hold, for the pool that shares memory between
/// models. Header reads only. A model that cannot load has no answer here; the
/// loader then gives the reason.
pub(crate) fn resident_weight_bytes(
    path: &Path,
    config: Option<&crate::serve::multi_model::EngineConfig>,
) -> Result<u64> {
    let gguf = gguf_storage::open(path)?;
    let context = crate::serve::operator_settings::resolve_context_for_gguf(
        &gguf, config.and_then(|c| c.requested_context),
    ).map_err(anyhow::Error::msg)?;
    let mut prepared = artifact::inspect(
        &gguf, path, Some(context.effective_tokens),
        config.and_then(|c| c.mmproj_path.as_deref()), g6::Gpu::expected(),
    )?.with_graft(config.and_then(|c| c.kv_graft_path.as_deref()), &gguf)?;
    let mode = config.map_or(EngineMode::SlotAware { max_slots: 4 }, |c| c.engine_mode);
    let want = Request {
        slots: crate::serve::deepseek41_slots(crate::serve::deepseek41_mode(mode)),
        slots_set: config.is_some_and(|c| !c.slots_by_default),
        context_set: config.is_some_and(|c| c.requested_context.is_some()),
        persistent: config.is_some_and(|c| c.kv_persist_dir.is_some()),
        kv_budget: config.and_then(|c| c.kv_cache_budget_bytes),
    };
    let capacity = CapacitySnapshot::for_info();
    let fit = prepared.fit(&gguf, None, &want, |plan| {
        ensure!(!plan.assess(&capacity)?.violates_physical, "too little memory");
        Ok(())
    })?;
    fit.refused.map_or(Ok(()), Err)?;
    fit.plan.weight_commitment_bytes()
}

impl Deepseek41LoadedModel {
    pub(super) fn adaptive_draft(&self) -> bool {
        self.plain_cost.is_some()
    }

    pub(crate) fn load_with_context(
        opts: &LoadOptions,
        effective_context: Option<u32>,
        admission: Option<ServingAdmission<'_>>,
    ) -> Result<Self> {
        let started = Instant::now();
        let gguf = gguf_storage::open(&opts.model_path).context("open DeepSeek-V4.1 GGUF set")?;
        ensure!(
            opts.glp_path.is_some() || opts.glp_alpha.is_none(),
            "DeepSeek-V4.1 --glp-alpha requires --glp"
        );
        ensure!(
            opts.tokenizer_path.is_none() && opts.config_path.is_none(),
            "DeepSeek-V4.1 requires its embedded GGUF tokenizer and config; remove --tokenizer and --config"
        );
        ensure!(
            opts.dwq_overlay_path.is_none(),
            "DeepSeek-V4.1 lossless serving does not support --dwq-overlay"
        );
        let slots = crate::serve::deepseek41_slots(
            admission.as_ref().map_or(EngineMode::SerialFifo, |load| load.config.engine_mode),
        );

        let mut ctx = GpuContext::new().context("DeepSeek-V4.1 Metal initialization")?;
        let gpu = match &admission {
            Some(_) => g6::Gpu::probe(&mut ctx)?,
            None => Default::default(),
        };
        let prepared = artifact::inspect(
            &gguf, &opts.model_path, effective_context, opts.mmproj_path.as_deref(), gpu,
        )?.with_graft(opts.kv_graft_path.as_deref(), &gguf)?;
        let glp = opts.glp_path.as_deref()
            .map(|path| crate::inference::glp::flash1017::read_policy(path, opts.glp_alpha, &gguf))
            .transpose()
            .map_err(crate::inference::glp::GlpLoadError::Unusable)?;
        let mut loaded = Self::load_prepared(
            &opts.model_path,
            gguf,
            prepared,
            glp,
            slots,
            admission.map(|load| (load, opts)),
            ctx,
            started,
        )?;
        if let Some(dir) = &opts.kv_persist_dir {
            loaded.session.enable_persistence(dir, opts.kv_persist_budget_bytes)?;
        }
        Ok(loaded)
    }

    pub(crate) fn for_calibration(
        path: &Path,
        gguf: GgufFile,
    ) -> Result<(Self, crate::inference::glp::flash1017::VerifiedTarget)> {
        let started = Instant::now();
        let prepared = artifact::inspect(&gguf, path, Some(4096), None, Default::default())?;
        ensure!(prepared.routes.execution.value == Execution::Served && prepared.draft.is_none() && prepared.vision.is_none(),
            "Flash-1214 calibration needs HF2Q_DEEPSEEK41_EXECUTION=served, speculation off and vision off");
        let target =
            crate::inference::glp::flash1017::VerifiedTarget::new(&gguf)?;
        let ctx = GpuContext::new().context("DeepSeek-V4.1 Metal initialization")?;
        let model = Self::load_prepared(path, gguf, prepared, None, 1, None, ctx, started)?;
        Ok((model, target))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_prepared(
        path: &Path,
        gguf: GgufFile,
        mut prepared: artifact::Prepared,
        glp: Option<crate::inference::glp::flash1017::Policy>,
        slots: u32,
        mut admission: Option<(ServingAdmission<'_>, &LoadOptions)>,
        ctx: GpuContext,
        started: Instant,
    ) -> Result<Self> {
        prepared.verify_companions()?;

        let model_id = gguf
            .metadata_string("general.name")
            .filter(|name| name.to_ascii_lowercase().contains("deepseek"))
            .map(|name| gguf_storage::model_name(name).to_owned())
            .or_else(|| gguf_storage::path_model_id(path))
            .context("missing DeepSeek-V4.1 model identity")?;
        let provenance = provenance::detect(&gguf);
        let on_disk_bytes = gguf_storage::file_bytes(&gguf)?;
        let model_path = prepared.first_shard.clone();
        let device = ctx.device().clone();
        let mut want = artifact::Request {
            slots,
            slots_set: true,
            context_set: true,
            persistent: false,
            kv_budget: None,
        };
        if let Some((load, opts)) = &admission {
            want.slots_set = !load.config.slots_by_default;
            want.context_set = load.config.requested_context.is_some();
            want.persistent = opts.kv_persist_dir.is_some();
            want.kv_budget = load.config.kv_cache_budget_bytes;
        }
        // Even a direct constructor without a serving ledger must pass the
        // same actual-device capacity gate before E5 fingerprints/maps the set.
        let fit = prepared.fit(&gguf, glp.as_ref(), &want, |plan| match &mut admission {
            Some((load, _)) => load.reserve(plan, &device),
            None => plan.require_admission(&CapacitySnapshot::for_device(&device)?),
        })?;
        if let Some(error) = fit.refused {
            return Err(error);
        }
        let plan = fit.plan;
        let context = prepared.context;
        let slots = plan.envelope.slots;
        if let Some(lowered) = &fit.lowered {
            tracing::warn!("{lowered}");
        }
        if prepared.stored_dense {
            tracing::warn!("memory is short, so this model's dense matrices run as stored; replies will be slower");
        }
        if let Some(reason) = prepared.routes.dropped_draft() {
            tracing::warn!(
                "speculative decoding is off ({reason}); replies will be about half as fast{}",
                if reason.ends_with("capacity") || reason == "kv-budget" {
                    ". A smaller --ctx, fewer --max-slots or a smaller quantization makes room for it"
                } else {
                    ""
                }
            );
        }
        if prepared.routes.execution.value == Execution::Served && device.name() != "Apple M5 Ultra" {
            tracing::warn!("the fast DeepSeek V4.1 path is untested on {}; its GPU supports it, so it is used", device.name());
        }
        let kv = plan.shared_kv.context("missing Flash-1017 shared KV plan")?;
        ensure!(
            kv.resident_bytes_per_slot == prepared.cache_bytes,
            "DeepSeek-V4.1 admission and target cache layouts disagree"
        );
        let quant_type = match &prepared.bundle {
            Some(_) => Deepseek41Profile::Lossless.name().to_owned(),
            None => crate::serve::quant_select::quant_type_from_gguf_path(&model_path)?.to_string(),
        };
        let execution = prepared.routes.execution.value;
        let resident_weight_bytes = plan.weight_commitment_bytes()?;
        let context = context as usize;
        let max_rows = context.min(usize::try_from(plan.envelope.prefill_rows)?);
        ensure!(max_rows >= slots as usize, "DeepSeek-V4.1 requires at least one row per slot");
        let (mut session, draft) = PrefixSession::load(
            gguf,
            ctx,
            context,
            max_rows,
            execution,
            prepared.bundle.as_ref().map(|b| b.manifest().text.identity_sha256.as_str()),
            crate::inference::models::deepseek4::flash1017::Modifiers {
                glp,
                graft: prepared.graft,
                stored_dense: prepared.stored_dense,
            },
            prepared.draft.as_ref().map(|d| (&d.header, d.digest.as_str())),
        )
        .context("load DeepSeek-V4.1 Flash-1017 verifier")?;
        let (vision, vision_projector) = match prepared.vision {
            Some(projector) => {
                let (mut encoder, metadata) = projector.load()?;
                if execution == Execution::Served {
                    encoder.enable_served();
                }
                (Some(encoder), Some(metadata))
            }
            None => (None, None),
        };
        session.reserve_slots(slots as usize)?;
        if plan.scratch_basis == (ScratchBasis::Flash1214Served { wide: true }) {
            session.bind_wide_solo()?;
        }
        Ok(Self {
            session,
            draft,
            routes: prepared.routes,
            plain_cost: (execution == Execution::Served).then(policy::PlainCost::default),
            vision,
            vision_projector,
            device,
            cfg: prepared.cfg,
            tokenizer: prepared.tokenizer,
            eos_token_ids: vec![prepared.eos],
            model_id,
            model_path,
            context_length: Some(context),
            chat_template: DeepseekEncoding::V41Flash1017.template().to_owned(),
            provenance,
            load_duration: started.elapsed(),
            quant_type: Some(quant_type),
            kv,
            on_disk_bytes,
            resident_weight_bytes,
        })
    }
}

impl LoadInfoBuilder for Deepseek41LoadedModel {
    fn build_load_info(
        &self,
        gguf: &GgufFile,
        load_wall_clock: Duration,
        kv_cache_budget_bytes: Option<u64>,
        _kv_spill_active: bool,
    ) -> LoadInfo {
        LoadInfo {
            model_id: self.model_id.clone(),
            arch_str: ARCH_DEEPSEEK41.to_owned(),
            arch_family: ArchFamily::Deepseek41,
            model_path: self.model_path.clone(),
            on_disk_bytes: self.on_disk_bytes,
            backend_chip: self.device.name(),
            backend: "mlx-native",
            n_layers: self.cfg.num_hidden_layers,
            hidden_size: self.cfg.hidden_size,
            vocab_size: self.cfg.vocab_size,
            n_attention_heads: self.cfg.num_attention_heads,
            n_key_value_heads: self.cfg.num_key_value_heads,
            head_dim: self.cfg.head_dim,
            sliding_window: Some(self.cfg.sliding_window),
            full_attention_interval: None,
            max_context_length: Some(self.cfg.max_position_embeddings),
            moe: Some(MoeShape {
                n_experts: self.cfg.num_experts,
                n_experts_per_tok: self.cfg.num_experts_per_tok,
            }),
            quant_label: self.quant_type.clone(),
            quant_bpw: load_info::compute_bpw(gguf),
            tokenizer_source: TokenizerSource::GgufEmbedded,
            eos_token_ids: self.eos_token_ids.clone(),
            bos_token_id: gguf.metadata_u32("tokenizer.ggml.bos_token_id"),
            chat_template_source: ChatTemplateSource::NativeEncoding {
                name: "DEEPSEEK_V41_FLASH_1017",
            },
            provenance: self.provenance.clone(),
            vision_projector: self.vision_projector.clone(),
            load_wall_clock,
            resident_weight_bytes: Some(self.resident_weight_bytes),
            kv_cache_budget_bytes,
            kv_spill_active: false,
            tq_kv_active: false,
            // G3 allocates compressed KV and index keys per producer, not
            // per consumer. Windows and pending ratio-two pools are fixed.
            kv_bytes_per_token_override: Some(self.kv.bytes_per_token),
            kv_fixed_bytes_per_slot_override: Some(
                self.kv.window_bytes + self.kv.compressor_state_bytes,
            ),
            gemma_warm_attention_kernel: None,
            default_routes: self.routes.audit(),
        }
    }
}
