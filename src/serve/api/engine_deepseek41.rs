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
    resource_admission::{CapacitySnapshot, ResourcePlan, SharedKvPlan},
    Deepseek4Config, ARCH_DEEPSEEK41,
};
use crate::serve::{
    deepseek_encoding::DeepseekEncoding,
    gpu::GpuContext,
    load_info::{
        self, ArchFamily, ChatTemplateSource, LoadInfo, LoadInfoBuilder, MoeShape, TokenizerSource,
    },
    load_resource_admission::{self, AllocationProfile, ServingAdmission},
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

/// Whether this host would draft, and none lies beside the model yet.
pub(crate) fn wants_drafter(gguf: &GgufFile, first_shard: &Path) -> bool {
    std::env::var_os("HF2Q_DEEPSEEK41_SPECULATION").is_none_or(|v| v != "off")
        && g6::host_matches()
        && artifact::drafter_beside(gguf, first_shard).is_none()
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
    artifact::inspect(gguf, path, Some(context), mmproj, true)
}

/// Everything a load reserves, for `info` and `serve` alike. The result is the
/// same plan without the automatic drafter, for a host that cannot hold both.
pub(crate) fn plan_load(
    prepared: &mut artifact::Prepared,
    plan: &mut ResourcePlan,
    glp: Option<&crate::inference::glp::flash1017::Policy>,
    persistent: bool,
    kv_budget: Option<u64>,
) -> Result<Option<ResourcePlan>> {
    use crate::inference::models::deepseek4::cache::flash1017::prefix::shelf::BUDGET;
    let mut plain = prepared.plan_companions(plan, glp, persistent, kv_budget)?;
    for plan in std::iter::once(&mut *plan).chain(&mut plain) {
        let slots = plan.envelope.slots;
        if let Some(policy) = glp {
            let rows = plan.envelope.prefill_rows.min(u64::from(prepared.context));
            crate::inference::glp::flash1017::plan(policy, plan, rows, slots)?;
        }
        if slots > 1 {
            // The joint worker's openings live outside every slot.
            plan.runtime_reserve_bytes = plan
                .runtime_reserve_bytes
                .checked_add(BUDGET as u64)
                .context("shared prompt opening reserve overflow")?;
        }
    }
    if let Some(budget) = kv_budget.filter(|&budget| budget != 0) {
        ensure!(
            budget >= plan.planned_kv_bytes,
            "--kv-cache-budget {budget} cannot hold all {} slots ({} bytes at context {}); raise it, or lower --max-slots or --ctx",
            plan.envelope.slots, plan.planned_kv_bytes, prepared.context
        );
    }
    Ok(plain)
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

        let prepared = artifact::inspect(
            &gguf, &opts.model_path, effective_context, opts.mmproj_path.as_deref(), admission.is_some(),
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
        let prepared = artifact::inspect(&gguf, path, Some(4096), None, false)?;
        ensure!(prepared.routes.execution.value == Execution::Served && prepared.draft.is_none() && prepared.vision.is_none(),
            "Flash-1214 calibration needs HF2Q_DEEPSEEK41_EXECUTION=served, speculation off and vision off");
        let target =
            crate::inference::glp::flash1017::VerifiedTarget::new(&gguf)?;
        let model = Self::load_prepared(path, gguf, prepared, None, 1, None, started)?;
        Ok((model, target))
    }

    fn load_prepared(
        path: &Path,
        gguf: GgufFile,
        mut prepared: artifact::Prepared,
        glp: Option<crate::inference::glp::flash1017::Policy>,
        slots: u32,
        admission: Option<(ServingAdmission<'_>, &LoadOptions)>,
        started: Instant,
    ) -> Result<Self> {
        let context = prepared.context;
        let mut plan = match &admission {
            Some((load, opts)) => load.plan(&gguf, context, opts)?,
            None => load_resource_admission::plan(
                &gguf,
                context,
                EngineMode::SerialFifo,
                AllocationProfile::default(),
                CapacitySnapshot::for_info().physical_memory_bytes()?,
            )?,
        };
        let limit = admission.as_ref().and_then(|(a, _)| a.config.kv_cache_budget_bytes);
        let persistent = admission.as_ref().is_some_and(|(_, o)| o.kv_persist_dir.is_some());
        let mut plain = plan_load(&mut prepared, &mut plan, glp.as_ref(), persistent, limit)?;
        if prepared.draft.is_some() {
            if let Err(error) = prepared.verify_companions() {
                // Only an automatic drafter has a plan without it.
                let Some(without) = plain.take() else { return Err(error) };
                tracing::warn!("the DSpark drafter cannot be used: {error:#}");
                prepared.without_draft("drafter-unusable")?;
                plan = without;
            }
        }

        let model_id = gguf
            .metadata_string("general.name")
            .filter(|name| name.to_ascii_lowercase().contains("deepseek"))
            .map(|name| gguf_storage::model_name(name).to_owned())
            .or_else(|| gguf_storage::path_model_id(path))
            .context("missing DeepSeek-V4.1 model identity")?;
        let provenance = provenance::detect(&gguf);
        let on_disk_bytes = gguf_storage::file_bytes(&gguf)?;
        let model_path = prepared.first_shard.clone();
        let ctx = GpuContext::new().context("DeepSeek-V4.1 Metal initialization")?;
        let device = ctx.device().clone();
        g6::validate_device(plan.scratch_basis, device.metal_device().name())?;
        prepared.routes.validate_device(device.metal_device().name())?;
        // Even a direct constructor without a serving ledger must pass the
        // same actual-device capacity gate before E5 fingerprints/maps the set.
        if let Some((load, _)) = admission {
            if load.reserve_or_plain(&plan, &device, plain.as_ref())? {
                prepared.without_draft("device-or-ledger-capacity")?;
                plan = plain.expect("only automatic drafts offer a plain plan");
            }
        } else {
            plan.require_admission(&CapacitySnapshot::for_device(&device)?)?;
        }
        if gguf.metadata_string("tokenizer.chat_template")
            .is_some_and(|own| own != DeepseekEncoding::V41Flash1017.template())
        {
            tracing::info!(
                target: crate::inference::models::route_default::AUDIT_TARGET,
                "this file's own chat template differs from the official one; hf2q uses its native V4.1 encoding"
            );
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
        let resident_weight_bytes = prepared.resident_bytes()?;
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
        if g6::wide_solo(plan.scratch_basis) {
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
