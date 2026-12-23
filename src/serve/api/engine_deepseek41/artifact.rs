//! Header-only eligibility for the two verifier shapes supported by G4.
//! A descriptor, portable manifest or canonical first shard must select the
//! same complete C5 generation. A local declaration is not authentication.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use mlx_native::{
    gguf::GgufFile,
    ops::deepseek41::DeepSeek41Shape,
};
use tokenizers::Tokenizer;

use super::g6::{self, Gpu};
use super::routes::Routes;
use super::vision_admission::{self, Projector};
use crate::convert::quant_selector::Deepseek41Profile;
use crate::core::{
    bounded_file::StableRegularFile,
    paired_artifact::{
        KEY_PAIR_GENERATION, KEY_PAIR_SCHEMA_VERSION, PAIR_METADATA_SCHEMA_VERSION,
    },
    provenance::{self, KEY_MMPROJ_SHA256, KEY_SOURCE_SHA256},
    split_artifact::{
        is_split_document_path, resolve_split_bundle, ResolvedSplitBundle, SplitCompanionRole,
        SPLIT_MANIFEST_FILE,
    },
};
use crate::inference::{
    models::deepseek4::{
        cache::flash1017::{prefix::Execution, storage::Plan},
        dspark,
        engram::reader::ENGRAM_TABLE_NAME,
        residency::{added_bytes, replaced},
        resource_admission::is_v41_elementwise,
        weights::{validate_profile_storage, validate_tensor_catalog},
        Deepseek4Config, Deepseek4Variant, ARCH_DEEPSEEK41,
    },
    vision::deepseek41::{ValidatedProjector, PROJECTOR},
};

const PROFILE: &str = Deepseek41Profile::Lossless.name();
const PROFILE_KEY: &str = "hf2q.quantization.profile";

pub(super) struct Companion {
    pub header: GgufFile,
    pub digest: String,
    path: PathBuf,
    bytes: u64,
}

#[derive(Default)]
struct Companions {
    draft: Option<Companion>,
    vision: Option<Projector>,
    // Active vision owns and checks its own retained descriptor at preflight.
    pending: Vec<(usize, StableRegularFile)>,
}

pub(crate) struct Prepared {
    pub(super) routes: Routes,
    pub(crate) graft: Option<crate::inference::models::deepseek4::flash1017::graft::Bank>,
    pub(super) draft: Option<Companion>,
    pub(super) vision: Option<Projector>,
    pub cfg: Deepseek4Config,
    pub context: u32,
    pub cache_bytes: u64,
    pub tokenizer: Tokenizer,
    pub eos: u32,
    /// hf2q's own published generation. Any other complete file runs without
    /// one, and without the companions only a generation can bind.
    pub bundle: Option<ResolvedSplitBundle>,
    pub first_shard: std::path::PathBuf,
    gpu: Gpu,
    pending: Vec<(usize, StableRegularFile)>,
}

/// What the operator asked for, and which of it is only a default.
pub(crate) struct Request {
    pub slots: u32,
    pub slots_set: bool,
    pub context_set: bool,
    pub persistent: bool,
    pub kv_budget: Option<u64>,
    /// What the user lets all loaded weights take.
    pub pool_budget: Option<u64>,
}

impl Request {
    pub fn serving(config: &crate::serve::multi_model::EngineConfig) -> Self {
        let mode = crate::serve::deepseek41_mode(config.engine_mode);
        Self {
            slots: crate::serve::deepseek41_slots(mode),
            slots_set: !config.slots_by_default,
            context_set: config.requested_context.is_some(),
            persistent: config.kv_persist_dir.is_some(),
            kv_budget: config.kv_cache_budget_bytes,
            pool_budget: crate::serve::multi_model::LoadedPool::user_budget(),
        }
    }
}

#[derive(Clone, Copy)]
struct Shape {
    context: u32,
    slots: u32,
    draft: bool,
    stored_dense: bool,
}

pub(crate) struct Fit {
    pub plan: super::ResourcePlan,
    /// Why not even the smallest permitted shape fits.
    pub refused: Option<anyhow::Error>,
    /// Defaults that were lowered, in words for the operator.
    pub lowered: Option<String>,
}

impl Prepared {
    pub(crate) fn with_graft(mut self, path: Option<&Path>, gguf: &GgufFile) -> Result<Self> {
        let Some(path) = path else {
            return Ok(self);
        };
        ensure!(
            self.routes.execution.value == Execution::Served,
            "Flash-1214 --kv-graft requires HF2Q_DEEPSEEK41_EXECUTION=served"
        );
        let finding = crate::inference::glp::checkpoint::identify(gguf)?;
        let made_for = crate::inference::glp::envelope::flash1017_checkpoint().names();
        if let Some(warning) = finding.admit_graft(&made_for).context("Flash-1214 graft")? {
            eprintln!("KV graft warning: {warning}");
        }
        let bank = crate::inference::models::deepseek4::flash1017::graft::Bank::read(
            path, self.context,
        )?;
        self.graft = Some(bank);
        Ok(self)
    }

    pub(crate) fn route_audit(&self) -> Vec<crate::inference::models::route_default::RouteAudit> {
        self.routes.audit()
    }

    pub(crate) fn without_draft(&mut self, reason: &'static str) -> Result<()> {
        self.routes.fallback(reason);
        self.draft = None;
        self.cache_bytes = u64::try_from(Plan::new(&self.cfg, self.context as usize, false)?.bytes())?;
        Ok(())
    }

    /// The shapes worth trying, best first. Defaults shrink to 128K and one
    /// conversation before dense matrices stay as stored, and those before
    /// drafting is given up. Shorter contexts are the last resort.
    fn shapes(&self, want: &Request) -> Vec<Shape> {
        const LONG: u32 = 131_072;
        let context_set = want.context_set || self.graft.is_some();
        let asked = self.context;
        let halves = std::iter::successors(Some(524_288u32), |context| Some(context / 2))
            .take_while(|&context| context >= self.cfg.sliding_window)
            .filter(|&context| !context_set && context < asked);
        let (long, short): (Vec<_>, Vec<_>) = halves.partition(|&context| context >= LONG);
        let slots: Vec<_> = [2, 1].into_iter()
            .filter(|&slots| !want.slots_set && slots < want.slots)
            .collect();
        let slots = [vec![want.slots], slots].concat();
        let drafts: &[bool] = match (self.routes.speculation.value, self.routes.automatic_draft()) {
            (true, true) => &[true, false],
            (true, false) => &[true],
            (false, _) => &[false],
        };
        let modes: Vec<_> = drafts.iter()
            .flat_map(|&draft| [(draft, false), (draft, true)])
            .collect();
        let mut shapes = Vec::new();
        for &(draft, stored_dense) in &modes {
            for &slots in &slots {
                for &context in std::iter::once(&asked).chain(&long) {
                    shapes.push(Shape { context, slots, draft, stored_dense });
                }
            }
        }
        let slots = *slots.last().expect("the requested slots");
        for context in short {
            for &(draft, stored_dense) in &modes {
                shapes.push(Shape { context, slots, draft, stored_dense });
            }
        }
        shapes
    }

    /// One authority for `info` and the loader: settle on the first shape that
    /// `admit` accepts. A refusal keeps the smallest plan for its numbers.
    pub(crate) fn fit(
        &mut self,
        gguf: &GgufFile,
        glp: Option<&crate::inference::glp::flash1017::Policy>,
        want: &Request,
        mut admit: impl FnMut(&super::ResourcePlan) -> Result<()>,
    ) -> Result<Fit> {
        if let Some(reason) = self.routes.exclusion(self.graft.is_some(), want.persistent) {
            self.without_draft(reason)?;
        }
        let asked = self.context;
        let mut drafting = None;
        let mut last = None;
        // The limit that turned a shape down, and the route reason it gives.
        let mut limit = ("memory", "memory-capacity");
        for shape in self.shapes(want) {
            let plan = self.plan(gguf, shape, glp)?;
            let weights = plan.weight_commitment_bytes()?;
            let kv_budget = want.kv_budget.filter(|&b| b != 0 && b < plan.planned_kv_bytes);
            let pool_budget = want.pool_budget.filter(|&b| b < weights);
            let refused = match (kv_budget, pool_budget) {
                (Some(budget), _) => Some(anyhow::anyhow!(
                    "--kv-cache-budget {budget} cannot hold all {} slots ({} bytes at context {}); raise it, or lower --max-slots or --ctx",
                    shape.slots, plan.planned_kv_bytes, shape.context
                )),
                (_, Some(budget)) => Some(anyhow::anyhow!(
                    "the model needs {:.1} GB for its weights and HF2Q_POOL_BUDGET_BYTES allows {:.1} GB; raise it, or choose a smaller quantization",
                    weights as f64 / 1e9, budget as f64 / 1e9
                )),
                _ => admit(&plan).err(),
            };
            let done = refused.is_none();
            if !done {
                limit = match (kv_budget, pool_budget) {
                    (Some(_), _) => ("--kv-cache-budget", "kv-budget"),
                    (_, Some(_)) => ("HF2Q_POOL_BUDGET_BYTES", "pool-budget"),
                    _ => ("memory", "memory-capacity"),
                };
                if shape.draft {
                    drafting = Some(limit.1);
                }
            }
            last = Some((shape, plan, refused));
            if done {
                break;
            }
        }
        let (shape, plan, refused) = last.context("DeepSeek-V4.1 has no serving shape")?;
        self.context = shape.context;
        self.routes.stored_dense = shape.stored_dense;
        if self.routes.speculation.value && !shape.draft {
            self.without_draft(drafting.unwrap_or("memory-capacity"))?;
        }
        self.cache_bytes = self.cache_bytes_at(shape)?;
        let mut lowered = Vec::new();
        if shape.context < asked {
            lowered.push(format!("context {} instead of {asked} tokens", shape.context));
        }
        if shape.slots < want.slots {
            lowered.push(format!("{} instead of {} conversations at once", shape.slots, want.slots));
        }
        let lowered = (refused.is_none() && !lowered.is_empty()).then(|| {
            let limit = limit.0;
            let more = match limit {
                "memory" if shape.slots > 1 => "fewer --max-slots or a smaller quantization".to_owned(),
                "memory" => "a smaller quantization".to_owned(),
                _ => format!("a larger {limit}"),
            };
            format!(
                "to fit in {limit} this model runs with {}{}; {more} allows more, and --ctx and --max-slots set your own values",
                lowered.join(" and "),
                if shape.context < 32_768 { ", too short for most coding agents" } else { "" }
            )
        });
        Ok(Fit { plan, refused, lowered })
    }

    fn cache_bytes_at(&self, shape: Shape) -> Result<u64> {
        Ok(u64::try_from(Plan::new(&self.cfg, shape.context as usize, shape.draft)?.bytes())?)
    }

    fn plan(
        &self,
        gguf: &GgufFile,
        shape: Shape,
        glp: Option<&crate::inference::glp::flash1017::Policy>,
    ) -> Result<super::ResourcePlan> {
        let mut plan = super::load_resource_admission::plan(
            gguf,
            shape.context,
            super::EngineMode::SlotAware { max_slots: shape.slots },
            Default::default(),
            super::CapacitySnapshot::for_info().physical_memory_bytes()?,
        )?;
        let execution = self.routes.execution.value;
        let served = execution == Execution::Served;
        // Tensors the graph cannot read as stored are copied. The stored form
        // is then left out of the mapping, except for a page at either end.
        let (mut kept, mut loading) = (0u64, 0u64);
        for spec in validate_tensor_catalog(gguf, &self.cfg)? {
            // The base plan already charges the expanded norms.
            if spec.name == ENGRAM_TABLE_NAME || is_v41_elementwise(&spec.name) {
                continue;
            }
            let info = gguf.tensor_info(&spec.name).expect("validated verifier tensor");
            let (keep, load) = added_bytes(&spec, info, served, shape.stored_dense);
            // Head8 replaces the source head, which only a drafter reads again.
            let released = served && !shape.draft && spec.name == "output.weight";
            let (keep, load) = if released { (0, keep + load) } else { (keep, load) };
            if replaced(&spec, info, shape.stored_dense) {
                let stored = u64::try_from(info.byte_len.saturating_sub(2 << 14))?;
                plan.resident_body_bytes = plan.resident_body_bytes.checked_sub(stored)
                    .context("copied weights exceed the file")?;
            }
            kept = kept.checked_add(u64::try_from(keep)?).context("copied weights overflow")?;
            loading = loading.checked_add(u64::try_from(load)?).context("copied weights overflow")?;
        }
        if served && self.cfg.num_hidden_layers == 40 {
            // Grouped prompts of 8192 rows are fitted to four slots.
            let wide = self.gpu.wide && self.graft.is_none() && g6::retained()
                && shape.slots == 4 && plan.envelope.prefill_rows == 2048 && shape.context >= 8192;
            g6::plan(&mut plan, &self.cfg, wide, loading)?;
        }
        if let Some(vision) = &self.vision {
            vision.plan(&mut plan)?;
        }
        if served {
            use crate::inference::models::deepseek4::cache::flash1017::storage::cut;
            let kv = plan
                .shared_kv
                .as_ref()
                .context("missing served target cache plan")?;
            let bytes = cut::scratch_per_slot(kv.window_bytes, kv.compressor_state_bytes);
            let scratch = plan
                .prefill_scratch_bytes
                .as_mut()
                .context("missing served scratch plan")?;
            *scratch = bytes
                .checked_mul(u64::from(plan.envelope.slots))
                .and_then(|delta| scratch.checked_add(delta))
                .context("Flash-1017 encoder recovery scratch overflow")?;
        }
        // The immutable owner planes are shared across all slots and snapshots.
        let graft = self.graft.as_ref().map_or(0, |bank| bank.bytes());
        plan.resident_body_bytes = [execution.served_bytes(&self.cfg)?, kept, graft]
            .into_iter()
            .try_fold(plan.resident_body_bytes, |total, bytes| total.checked_add(bytes))
            .context("V4.1 served weights overflow")?;
        if let Some(draft) = self.draft.as_ref().filter(|_| shape.draft) {
            ensure!(
                shape.slots == 1 || served,
                "joint DSpark requires HF2Q_DEEPSEEK41_EXECUTION=served"
            );
            plan.include_dspark(self.cache_bytes_at(shape)?, draft.bytes, self.cfg.hidden_size)?;
        }
        if shape.slots > 1 {
            // The joint worker's shared openings live outside every slot.
            use crate::inference::models::deepseek4::cache::flash1017::prefix::shelf::BUDGET;
            plan.runtime_reserve_bytes = plan.runtime_reserve_bytes.checked_add(BUDGET as u64)
                .context("shared prompt opening reserve overflow")?;
        }
        if let Some(policy) = glp {
            let rows = plan.envelope.prefill_rows.min(u64::from(shape.context));
            crate::inference::glp::flash1017::plan(policy, &mut plan, rows, shape.slots)?;
        }
        Ok(plan)
    }

    pub(crate) fn vision_summary(&self, slots: u32) -> Option<String> {
        let vision = self.vision.as_ref()?;
        Some(format!(
            "deepseek41v enabled; projector {} ({} resident bytes; {} scratch bytes)",
            vision.path().display(),
            vision.resident_bytes,
            vision_admission::scratch_bytes(slots)
        ))
    }

    pub(crate) fn check_draft_path(&self, path: &Path) -> Result<()> {
        if let Some(draft) = &self.draft {
            ensure!(
                path.canonicalize()? == draft.path.canonicalize()?,
                "serve would draft with {} and not with this file",
                shown(&draft.path)
            );
        }
        Ok(())
    }

    /// Activation checks remaining companion bytes on the header FDs.
    pub fn verify_companions(&mut self) -> Result<()> {
        for (index, file) in &mut self.pending {
            let bundle = self.bundle.as_ref().context("companion without a generation")?;
            let companion = &bundle.manifest().companions[*index];
            ensure!(
                file.sha256()?.as_deref() == Some(companion.file.sha256.as_str()),
                "DeepSeek-V4.1 companion {} changed or failed its SHA-256 binding",
                companion.file.name
            );
        }
        Ok(())
    }
}

pub(super) fn inspect(
    gguf: &GgufFile,
    path: &Path,
    context: Option<u32>,
    mmproj: Option<&Path>,
    gpu: Gpu,
) -> Result<Prepared> {
    let vision_request = vision_admission::request(mmproj)?;
    let bound_vision = vision_request == vision_admission::Request::Bound;
    ensure!(
        gguf.metadata_string("general.architecture") == Some(ARCH_DEEPSEEK41),
        "expected the deepseek41 text verifier"
    );
    let cfg = Deepseek4Config::from_gguf(gguf).context("DeepSeek-V4.1 metadata")?;
    let context = context.unwrap_or(cfg.max_position_embeddings);
    ensure!(
        (cfg.sliding_window..=cfg.max_position_embeddings).contains(&context),
        "DeepSeek-V4.1 serving context {context} must be in {}..={}",
        cfg.sliding_window, cfg.max_position_embeddings
    );
    validate_geometry(&cfg)?;
    if cfg.num_hidden_layers == 40 {
        // The rule a Hub file meets before its download, on the same contents.
        crate::inference::models::deepseek4::admission::validate(gguf)?;
    }
    validate_weights(gguf, &cfg)?;
    // The contents above decide whether the model runs. A generation only adds
    // the companions and tuned reservations that hf2q measured for it.
    let bundle = match (gguf.metadata_string(PROFILE_KEY) == Some(PROFILE))
        .then(|| selected_bundle(gguf, path, &cfg))
    {
        Some(Ok(bundle)) => Some(bundle),
        Some(Err(error)) => {
            tracing::warn!("hf2q package details unavailable: {error:#}");
            None
        }
        None => None,
    };
    ensure!(
        !bound_vision || bundle.is_some(),
        "HF2Q_DEEPSEEK41_VISION=on needs a model converted by hf2q with its projector; name any other with --mmproj"
    );
    let first_shard = match &bundle {
        Some(bundle) => bundle.first_shard_path().to_owned(),
        None => gguf.shard_info(0).and_then(|s| s.path.clone())
            .context("DeepSeek-V4.1 requires file-backed weights")?,
    };
    for extra in bundle.iter().flat_map(|bundle| &bundle.manifest().companions) {
        if bundle.as_ref().is_some_and(|bundle| bundle.member(&extra.file.name).is_err()) {
            tracing::warn!("{} is missing from this model's files; the model runs without it", extra.file.name);
        }
    }
    // Look for a drafter only if one would be used.
    let drafting = Routes::resolve(cfg.num_hidden_layers, Some(""), gpu)?.speculation.value;
    let bound = bundle.as_ref().and_then(|bundle| {
        let drafter = bundle.manifest().companions.iter()
            .find(|c| c.role == SplitCompanionRole::DsparkDrafter)?;
        bundle.member(&drafter.file.name).ok().map(|_| drafter.file.sha256.as_str())
    });
    let beside = (drafting && bound.is_none()).then(|| find_drafter(gguf, &first_shard)).flatten();
    let drafter = bound.or(beside.as_ref().map(|draft| draft.digest.as_str()));
    let mut routes = Routes::resolve(
        cfg.num_hidden_layers, drafter, gpu,
    )?;
    let speculate = routes.speculation.value;
    let Companions { mut draft, mut vision, pending } =
        match &bundle {
            Some(bundle) => {
                dspark::validate_ranges(gguf, dspark::ArtifactRole::Target)?;
                match inspect_companions(gguf, bundle, speculate, bound_vision) {
                    Ok(companions) => Companions {
                        draft: companions.draft.or(beside.filter(|_| speculate)),
                        ..companions
                    },
                    // Someone who asked for a companion is told why there is none.
                    Err(error) if bound_vision || (speculate && !routes.automatic_draft()) => {
                        return Err(error)
                    }
                    Err(error) => {
                        tracing::warn!("the companions of this model cannot be used: {error:#}");
                        if speculate {
                            routes.fallback("drafter-unusable");
                        }
                        Companions::default()
                    }
                }
            }
            None => Companions { draft: beside.filter(|_| speculate), ..Default::default() },
        };
    let cache_bytes =
        u64::try_from(Plan::new(&cfg, context as usize, routes.speculation.value)?.bytes())?;
    if let vision_admission::Request::File(path) = &vision_request {
        vision = Some(vision_admission::open_file(gguf, path)?);
    }
    // Info cannot probe Metal. Reserve the worst case for served DSpark;
    // the plain plan and automatic fallback both drop the entire companion.
    if routes.execution.value == Execution::Served {
        if let Some(draft) = &mut draft {
            draft.bytes = draft
                .bytes
                .checked_add(dspark::PACKED_DRAFT_BYTES)
                .context("DSpark packed projections overflow")?;
        }
    }
    let (tokenizer, eos) = crate::inference::models::deepseek4::admission::tokenizer(gguf)?;
    Ok(Prepared {
        routes,
        graft: None,
        cfg,
        context,
        cache_bytes,
        tokenizer,
        eos,
        bundle,
        first_shard,
        gpu,
        pending,
        vision,
        draft,
    })
}

fn validate_geometry(cfg: &Deepseek4Config) -> Result<()> {
    let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
        bail!("DeepSeek-V4.1 requires Flash-1017 geometry");
    };
    let shape = [DeepSeek41Shape::Main, DeepSeek41Shape::SyntheticMain]
        .into_iter()
        .find(|shape| {
            cfg.hidden_size as usize == shape.hidden_dim()
                && cfg.num_experts as usize == shape.experts()
                && cfg.expert_intermediate_size as usize == shape.intermediate_dim()
                && cfg.num_experts_per_tok as usize == shape.top_k()
        })
        .context("unsupported DeepSeek-V4.1 verifier geometry")?;
    ensure!(
        cfg.num_attention_heads == 64
            && cfg.rope_head_dim == 64
            && cfg.output_groups == 8
            && cfg.index_num_heads == 32
            && cfg.index_top_k == 512,
        "unsupported DeepSeek-V4.1 attention or indexer geometry"
    );
    let hash = &extra.engram;
    let compatible = match shape {
        DeepSeek41Shape::Main => {
            cfg.num_hidden_layers == 40
                && cfg.vocab_size == 129_280
                && cfg.q_lora_rank == 1280
                && cfg.o_lora_rank == 1024
                && extra.candidate_block_size == 8
                && extra.candidate_top_k_blocks == 2048
                && extra.engram_head_dim == 256
                && hash.layers() == [1, 14]
                && hash.ngram_size() == 4
                && hash.heads_per_ngram() == 8
                && hash.total_table_rows() == 768_022_850
        }
        DeepSeek41Shape::SyntheticMain => {
            cfg.num_hidden_layers == 8
                && cfg.q_lora_rank == 128
                && cfg.o_lora_rank == 64
                && extra.candidate_block_size == 2
                && extra.candidate_top_k_blocks == 1
                && extra.engram_head_dim == 32
                && hash.layers() == [1, 5]
                && hash.ngram_size() == 3
                && hash.heads_per_ngram() == 2
        }
        _ => false,
    };
    ensure!(compatible, "incompatible Flash-1017 projection, candidate or Engram layout");
    Ok(())
}

/// Every verifier tensor is present, and only the Engram table stays off the
/// GPU. Shard order and count are the publisher's choice.
fn validate_weights(gguf: &GgufFile, cfg: &Deepseek4Config) -> Result<()> {
    let specs = validate_tensor_catalog(gguf, cfg)?;
    if let Err(error) = validate_profile_storage(gguf, cfg, &specs) {
        tracing::warn!("hf2q profile label ignored: {error}");
    }
    for spec in specs {
        let table = spec.name == ENGRAM_TABLE_NAME;
        ensure!(
            gguf.is_tensor_excluded(&spec.name) == table,
            "DeepSeek-V4.1 {} must {}be mapped to the GPU",
            spec.name, if table { "not " } else { "" }
        );
    }
    Ok(())
}

fn selected_bundle(gguf: &GgufFile, path: &Path, cfg: &Deepseek4Config) -> Result<ResolvedSplitBundle> {
    // Anchor to the opened member, never re-resolve a public descriptor that
    // a later conversion may already have replaced with a newer generation.
    let first = if is_split_document_path(path) {
        gguf.shard_info(0).and_then(|s| s.path.as_deref())
            .context("Flash-1017 requires a file-backed shard set")?
    } else {
        path
    };
    let manifest_path = first.with_file_name(SPLIT_MANIFEST_FILE);
    let bundle = resolve_split_bundle(&manifest_path)
        .with_context(|| format!("resolve Flash-1017 generation {}", manifest_path.display()))?
        .context("missing Flash-1017 split manifest")?;
    let manifest = bundle.manifest();
    ensure!(
        manifest.profile == PROFILE
            && manifest.text.architecture == ARCH_DEEPSEEK41
            && manifest.text.embedding_length == u64::from(cfg.hidden_size)
            && manifest.text.shards.len() == gguf.shard_count()
            && gguf.metadata_string(KEY_PAIR_GENERATION) == Some(manifest.generation.as_str())
            && gguf.metadata_string(KEY_PAIR_SCHEMA_VERSION) == Some(PAIR_METADATA_SCHEMA_VERSION),
        "Flash-1017 manifest does not match the selected text generation"
    );
    if cfg.num_hidden_layers == 40 {
        let receipt = super::super::local_artifacts::split_conversion_receipt(&bundle)?
            .context("Flash-1214 requires a source receipt; reconvert from the pinned checkpoint")?;
        receipt.source.verify_flash1214()?;
    }
    for (index, record) in manifest.text.shards.iter().enumerate() {
        let shard = gguf.shard_info(index).context("missing Flash-1017 shard")?;
        let member = bundle.generation_dir().join(&record.name);
        let retained = StableRegularFile::from_open_file(gguf.try_clone_shard_file(index)?, &member, record.bytes)?
            .context("Flash-1017 member length differs from its manifest")?;
        ensure!(
            shard.file_len == record.bytes && retained.is_stable()?
                && (index + 1 == gguf.shard_count() || record.bytes <= 50_000_000_000),
            "invalid or changed Flash-1017 member {}", record.name
        );
    }
    Ok(bundle)
}

/// A drafter published separately: beside the model, else one that this
/// machine already holds. Its tensors say what it is; the name only orders
/// several of them.
pub(super) fn find_drafter(text: &GgufFile, first_shard: &Path) -> Option<Companion> {
    if let Some(draft) = drafter_beside(text, first_shard) {
        tracing::info!("using the DSpark drafter {} beside the model", shown(&draft.path));
        return Some(draft);
    }
    // Any drafter that fits keeps the answers exact, whoever published it. One
    // from the model's own repository or publisher is likelier to guess well.
    let own = hub_repository(first_shard).unwrap_or_default();
    let publisher = |repository: &str| repository.split('/').next().map(str::to_owned);
    let folders = |parent: PathBuf| {
        std::fs::read_dir(parent).into_iter().flatten().filter_map(|entry| Some(entry.ok()?.path()))
    };
    let mut cached: Vec<_> = folders(crate::input::hf_download::hf_hub_cache_dir())
        .flat_map(|repository| folders(repository.join("snapshots")))
        .flat_map(|snapshot| [snapshot.join("dspark"), snapshot])
        .collect();
    cached.sort_by_cached_key(|folder| {
        let repository = hub_repository(folder).unwrap_or_default();
        (repository != own, publisher(&repository) != publisher(&own), folder.clone())
    });
    let draft = first_drafter(text, cached, |_, _| ())?;
    tracing::info!(
        target: crate::inference::models::route_default::AUDIT_TARGET,
        "no usable drafter lies beside the model; using {} from this machine",
        shown(&draft.path)
    );
    Some(draft)
}

/// The repository that a file or folder of the Hugging Face cache belongs to.
fn hub_repository(path: &Path) -> Option<String> {
    path.iter()
        .rev()
        .find_map(|part| part.to_str()?.strip_prefix("models--"))
        .map(|name| name.replacen("--", "/", 1))
}

/// A file as a log may name it: without the folders of this machine.
fn shown(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    match hub_repository(path) {
        Some(repository) => format!("{repository}/{name}"),
        None => name.into_owned(),
    }
}

/// Next to the model or in a `dspark` folder.
pub(super) fn drafter_beside(text: &GgufFile, first_shard: &Path) -> Option<Companion> {
    let folders: Vec<_> = crate::inference::gguf_storage::companion_folders(first_shard)
        .into_iter()
        .flat_map(|folder| [folder.join("dspark"), folder].into_iter().rev())
        .collect();
    first_drafter(text, folders, |path, error| {
        tracing::warn!("skipping drafter {}: {error:#}", shown(path));
    })
}

/// The first usable drafter in `folders`, in their order.
fn first_drafter(
    text: &GgufFile,
    folders: Vec<PathBuf>,
    skipped: impl Fn(&Path, anyhow::Error),
) -> Option<Companion> {
    let mut found: Vec<_> = folders
        .iter()
        .filter_map(|folder| std::fs::read_dir(folder).ok())
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
            // One that is named a drafter and is not one deserves a warning.
            // Opening something else, such as a pipe, could wait forever.
            name.ends_with(".gguf")
                && path.metadata().is_ok_and(|entry| entry.is_file())
                && (name.contains("dspark") || counts_like_a_drafter(path))
        })
        .collect();
    // Nearest folder first, then unquantized, then a stable order.
    let name = |path: &std::path::PathBuf| path.to_string_lossy().to_ascii_lowercase();
    found.sort_by_key(|path| {
        let folder = folders.iter().position(|f| path.parent() == Some(f.as_path()));
        (folder, !name(path).contains("bf16"), name(path))
    });
    found.dedup();
    found.into_iter().find_map(|path| match open_drafter(text, &path) {
        Ok(draft) => Some(draft),
        Err(error) => {
            skipped(&path, error);
            None
        }
    })
}

fn counts_like_a_drafter(path: &Path) -> bool {
    use std::os::unix::fs::FileExt;
    let mut head = [0; 16];
    std::fs::File::open(path).is_ok_and(|file| file.read_exact_at(&mut head, 0).is_ok())
        && dspark::counts_like_a_drafter(&head)
}

fn open_drafter(text: &GgufFile, path: &Path) -> Result<Companion> {
    let bytes = std::fs::metadata(path)?.len();
    let mut file = [StableRegularFile::open_operator_path_exact(path, bytes)?
        .context("the drafter is not a regular file")?];
    let header = dspark::open_header(path, dspark::ArtifactRole::Drafter)?;
    let (_, storage) = dspark::inspect_drafter(&header)?;
    dspark::inspect_target(text)?;
    let digest = crate::core::bounded_file::digests::sha256_members(
        &mut file,
        crate::serve::api::state::default_cache_dir().as_deref(),
        |_, _| {},
    )?
    .remove(0)
    .context("the drafter changed while it was read")?;
    ensure!(
        crate::input::hf_download::corrupt_blob(path, &digest).is_none(),
        "the downloaded file is damaged; delete it and download it again"
    );
    ensure!(file[0].is_stable()?, "the drafter was replaced while it was read");
    // Restored projections are held unquantized.
    let bytes = match storage {
        dspark::DsparkStorage::Bf16 => bytes,
        dspark::DsparkStorage::Q8_0 => bytes.checked_mul(2).context("drafter size overflow")?,
    };
    Ok(Companion { header, digest, path: path.to_owned(), bytes })
}

fn inspect_companions(
    text: &GgufFile,
    bundle: &ResolvedSplitBundle,
    speculate: bool,
    enable_vision: bool,
) -> Result<Companions> {
    let mut result = Companions::default();
    let manifest = bundle.manifest();
    ensure!(
        !enable_vision || bundle.projector_path().is_some(),
        "HF2Q_DEEPSEEK41_VISION=on requires a generation-bound deepseek41v mmproj"
    );
    if speculate {
        // Both D1 inspectors pin the same token map and target geometry.
        dspark::inspect_target(text).context("DSpark target compatibility")?;
    }
    for (index, companion) in manifest.companions.iter().enumerate() {
        // An extra that is missing or will not be used cannot be wrong.
        let used = match companion.role {
            SplitCompanionRole::VisionProjector => enable_vision,
            SplitCompanionRole::DsparkDrafter => speculate,
        };
        if !used || bundle.member(&companion.file.name).is_err() {
            continue;
        }
        let path = bundle.generation_dir().join(&companion.file.name);
        let file = StableRegularFile::open_exact(&path, companion.file.bytes)?
            .with_context(|| format!("invalid DeepSeek-V4.1 companion {}", path.display()))?;
        let header = GgufFile::from_file_with_limits(
            file.try_clone()?,
            vision_admission::header_limits(),
        ).with_context(|| format!("read companion header {}", path.display()))?;
        ensure!(
            header.metadata_string(KEY_PAIR_GENERATION) == Some(manifest.generation.as_str())
                && file.is_stable()?,
            "changed or foreign DeepSeek-V4.1 companion {}", companion.file.name
        );
        match companion.role {
            SplitCompanionRole::VisionProjector => {
                ensure!(
                    companion.architecture == PROJECTOR
                        && text.metadata_string(KEY_MMPROJ_SHA256) == Some(companion.file.sha256.as_str())
                        && header.metadata_string(KEY_PAIR_SCHEMA_VERSION) == Some(PAIR_METADATA_SCHEMA_VERSION)
                        && header.metadata_string(KEY_SOURCE_SHA256) == text.metadata_string(KEY_SOURCE_SHA256),
                    "DeepSeek-V4.1 mmproj binding does not match its text generation"
                );
                provenance::artifact_identity::require_file_authority(&header)?;
                ValidatedProjector::new(&header)?.validate_text(text)?;
                dspark::validate_ranges(&header, dspark::ArtifactRole::Target)?;
                result.vision = Some(Projector::new(header, file, &path, &companion.file.sha256)?);
            }
            SplitCompanionRole::DsparkDrafter => {
                let (_, storage) = dspark::inspect_drafter(&header).context("DSpark companion")?;
                ensure!(
                    storage == dspark::DsparkStorage::Bf16
                        && header.metadata_string(PROFILE_KEY) == Some("dspark-bf16-mxfp4-lossless"),
                    "expected the lossless DeepSeek-V4.1 DSpark companion"
                );
                result.draft = Some(Companion {
                    header,
                    digest: companion.file.sha256.clone(),
                    path,
                    bytes: companion.file.bytes,
                });
                result.pending.push((index, file));
            }
        }
    }
    Ok(result)
}
