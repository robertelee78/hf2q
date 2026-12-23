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

use super::routes::Routes;
use super::vision_admission::{self, Projector};
use crate::convert::quant_selector::Deepseek41Profile;
use crate::core::{
    bounded_file::StableRegularFile,
    paired_artifact::{
        path_entry_exists, KEY_PAIR_GENERATION, KEY_PAIR_SCHEMA_VERSION, PAIR_METADATA_SCHEMA_VERSION,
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
        residency::served_bytes,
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
    pub resident_weight_bytes: u64,
    pub tokenizer: Tokenizer,
    pub eos: u32,
    /// hf2q's own published generation. Any other complete file runs without
    /// one, and without the companions only a generation can bind.
    pub bundle: Option<ResolvedSplitBundle>,
    pub first_shard: std::path::PathBuf,
    /// Extra bytes when dense matrices are expanded to the served layout.
    expanded_bytes: u64,
    pending: Vec<(usize, StableRegularFile)>,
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
        crate::inference::glp::flash1017::VerifiedTarget::new(gguf)
            .context("Flash-1214 graft checkpoint mismatch")?;
        let bank = crate::inference::models::deepseek4::flash1017::graft::Bank::read(
            path, self.context,
        )?;
        self.resident_weight_bytes = self.resident_weight_bytes.checked_add(bank.bytes())
            .context("Flash-1214 graft resident size overflow")?;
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

    /// Keep a plain alternative only for automatic drafts. Both plans start
    /// from the same uncharged base; only the selected one may be reserved.
    pub(crate) fn plan_companions(
        &mut self,
        plan: &mut super::ResourcePlan,
        glp: Option<&crate::inference::glp::flash1017::Policy>,
        persistent: bool,
        kv_budget: Option<u64>,
    ) -> Result<Option<super::ResourcePlan>> {
        if let Some(reason) = self.routes.exclusion(
            plan.envelope, self.graft.is_some(), persistent,
        ) {
            self.without_draft(reason)?;
        }
        let plain = self.routes.automatic_draft().then(|| plan.clone());
        self.charge(plan, glp, self.draft.as_ref(), persistent)?;
        let Some(mut plain) = plain else { return Ok(None) };
        self.charge(&mut plain, glp, None, persistent)?;
        let reason = if kv_budget.is_some_and(|b| b != 0 && b < plan.planned_kv_bytes) {
            Some("kv-budget")
        } else if plan.assess(&super::CapacitySnapshot::for_info())?.violates_physical {
            Some("physical-capacity")
        } else {
            None
        };
        if let Some(reason) = reason {
            self.without_draft(reason)?;
            *plan = plain;
            return Ok(None);
        }
        Ok(Some(plain))
    }

    // One eligibility authority for info, load and automatic modifier selection.
    fn scratch_basis(
        &self,
        envelope: crate::inference::models::deepseek4::resource_admission::ScratchEnvelope,
        glp: Option<&crate::inference::glp::flash1017::Policy>,
        draft: Option<&Companion>,
        persistent: bool,
    ) -> Option<crate::inference::models::deepseek4::resource_admission::ScratchBasis> {
        if self.routes.execution.value != Execution::Served || self.graft.is_some()
            || (glp.is_some() && (self.vision.is_some() || persistent))
        {
            return None;
        }
        super::g6::basis(envelope, draft.is_some(), glp)
    }

    fn charge(
        &self,
        plan: &mut super::ResourcePlan,
        glp: Option<&crate::inference::glp::flash1017::Policy>,
        draft: Option<&Companion>,
        persistent: bool,
    ) -> Result<()> {
        let execution = self.routes.execution.value;
        let basis = self.scratch_basis(plan.envelope, glp, draft, persistent);
        super::g6::plan(plan, &self.cfg, basis)?;
        if let Some(vision) = &self.vision {
            vision.plan(plan)?;
        }
        if let Some(bank) = &self.graft {
            // The immutable owner planes are shared across all slots and snapshots.
            plan.resident_body_bytes = plan.resident_body_bytes.checked_add(bank.bytes())
                .context("Flash-1214 graft resident size overflow")?;
        }
        if execution == Execution::Served {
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
        plan.resident_body_bytes = plan
            .resident_body_bytes
            .checked_add(execution.served_bytes(&self.cfg)?)
            .and_then(|bytes| bytes.checked_add(self.expanded_bytes))
            .context("V4.1 served weights overflow")?;
        if let Some(draft) = draft {
            ensure!(
                plan.envelope.slots == 1 || execution == Execution::Served,
                "joint DSpark requires HF2Q_DEEPSEEK41_EXECUTION=served"
            );
            plan.include_dspark(self.cache_bytes, draft.bytes, self.cfg.hidden_size)?;
        }
        Ok(())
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

    pub(super) fn resident_bytes(&self) -> Result<u64> {
        self.resident_weight_bytes.checked_add(self.draft.as_ref().map_or(0, |d| d.bytes))
            .context("DeepSeek-V4.1 resident weights overflow")
    }

    pub(crate) fn check_draft_path(&self, path: &Path) -> Result<()> {
        if self.draft.is_some() && self.bundle.is_some() {
            ensure!(
                path.canonicalize()?
                    == self
                        .bundle
                        .as_ref()
                        .context("the drafter has no generation")?
                        .generation_dir()
                        .join("dspark.gguf")
                        .canonicalize()?,
                "DSpark must use the selected generation's companion"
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
    serving: bool,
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
    let (resident_weight_bytes, expanded_bytes) = validate_weights(gguf, &cfg)?;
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
    // Look for a drafter only if one would be used.
    let drafting = Routes::resolve(cfg.num_hidden_layers, Some(""), serving)?.speculation.value;
    let beside = match &bundle {
        None if drafting => find_drafter(gguf, &first_shard),
        _ => None,
    };
    let manifest = bundle.as_ref().map(ResolvedSplitBundle::manifest);
    let drafter = manifest.and_then(|m| m.companions.iter()
        .find(|c| c.role == SplitCompanionRole::DsparkDrafter)
        .map(|c| c.file.sha256.as_str()))
        .or(beside.as_ref().map(|draft| draft.digest.as_str()));
    let mut routes = Routes::resolve(
        cfg.num_hidden_layers, drafter, serving,
    )?;
    let speculate = routes.speculation.value;
    let Companions { mut draft, mut vision, pending } =
        match &bundle {
            Some(bundle) => {
                dspark::validate_ranges(gguf, dspark::ArtifactRole::Target)?;
                match inspect_companions(gguf, bundle, speculate, bound_vision) {
                    Ok(companions) => companions,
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
    let resident_weight_bytes = resident_weight_bytes
        .checked_add(routes.execution.value.served_bytes(&cfg)?)
        .and_then(|bytes| bytes.checked_add(vision.as_ref().map_or(0, |v| v.resident_bytes)))
        .context("DeepSeek-V4.1 resident weights overflow")?;
    let (tokenizer, eos) = crate::inference::models::deepseek4::admission::tokenizer(gguf)?;
    Ok(Prepared {
        routes,
        graft: None,
        cfg,
        context,
        cache_bytes,
        resident_weight_bytes,
        tokenizer,
        eos,
        bundle,
        first_shard,
        expanded_bytes,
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

/// Resident bytes in the runtime layout, and how many of them the file itself
/// does not hold. Shard order and count are the publisher's choice.
fn validate_weights(gguf: &GgufFile, cfg: &Deepseek4Config) -> Result<(u64, u64)> {
    let mut resident = 0u64;
    let mut expanded = 0u64;
    let specs = validate_tensor_catalog(gguf, cfg)?;
    if let Err(error) = validate_profile_storage(gguf, cfg, &specs) {
        tracing::warn!("hf2q profile label ignored: {error}");
    }
    for spec in specs {
        let info = gguf.tensor_info(&spec.name).expect("validated verifier tensor");
        let table = spec.name == ENGRAM_TABLE_NAME;
        ensure!(
            gguf.is_tensor_excluded(&spec.name) == table,
            "DeepSeek-V4.1 {} must {}be mapped to the GPU",
            spec.name, if table { "not " } else { "" }
        );
        if !table {
            let bytes = served_bytes(&spec, info);
            expanded = expanded.checked_add(u64::try_from(bytes.saturating_sub(info.byte_len))?)
                .context("DeepSeek-V4.1 expanded weight size overflow")?;
            resident = resident.checked_add(u64::try_from(bytes)?)
                .context("DeepSeek-V4.1 resident weight size overflow")?;
        }
    }
    Ok((resident, expanded))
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
    if let Some((path, draft)) = drafter_beside(text, first_shard) {
        tracing::info!("using the DSpark drafter {} beside the model", shown(&path));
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
    let (path, draft) = first_drafter(text, cached, |_, _| ())?;
    tracing::info!(
        target: crate::inference::models::route_default::AUDIT_TARGET,
        "no usable drafter lies beside the model; using {} from this machine",
        shown(&path)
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
pub(super) fn drafter_beside(text: &GgufFile, first_shard: &Path) -> Option<(PathBuf, Companion)> {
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
) -> Option<(PathBuf, Companion)> {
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
        Ok(draft) => Some((path, draft)),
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
    Ok(Companion { header, digest, bytes })
}

fn inspect_companions(
    text: &GgufFile,
    bundle: &ResolvedSplitBundle,
    speculate: bool,
    enable_vision: bool,
) -> Result<Companions> {
    let mut result = Companions::default();
    let manifest = bundle.manifest();
    let has_projector = bundle.projector_path().is_some();
    ensure!(
        !enable_vision || has_projector,
        "HF2Q_DEEPSEEK41_VISION=on requires a generation-bound deepseek41v mmproj"
    );
    let has_drafter = manifest.companions.iter().any(|c| c.role == SplitCompanionRole::DsparkDrafter);
    ensure!(
        has_projector == text.metadata(KEY_MMPROJ_SHA256).is_some()
            && has_projector == path_entry_exists(&bundle.generation_dir().join("mmproj.gguf"))?
            && has_drafter == path_entry_exists(&bundle.generation_dir().join("dspark.gguf"))?,
        "DeepSeek-V4.1 mmproj or DSpark companion membership disagrees with the selected generation"
    );
    if speculate {
        // Both D1 inspectors pin the same token map and target geometry.
        dspark::inspect_target(text).context("DSpark target compatibility")?;
    }
    for (index, companion) in manifest.companions.iter().enumerate() {
        // An extra that will not be used cannot be wrong.
        let used = match companion.role {
            SplitCompanionRole::VisionProjector => enable_vision,
            SplitCompanionRole::DsparkDrafter => speculate,
        };
        if !used {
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
                    bytes: companion.file.bytes,
                });
                result.pending.push((index, file));
            }
        }
    }
    Ok(result)
}
