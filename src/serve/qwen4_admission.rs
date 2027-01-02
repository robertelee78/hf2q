//! ADR-069 L2/E3. Qwen4 has its own worker and memory plan. Any GGUF of the
//! model is accepted; `serve`, `generate` and `info` route here by themselves.
mod companions;
mod launch;
mod plan;

pub(crate) use companions::open;
pub(super) use launch::{generate, serve};
pub(crate) use launch::calibrate;
pub(super) use plan::MARKS;

use super::api::engine::EngineMode;
use super::multi_model::{EngineConfig, LoadedPool};
use super::resident_memory::{self, Commitment, Ledger, Reservation};
use super::{dflash2_policy, operator_settings};
use crate::cli;
use crate::inference::glp::{self, flash1017::AdmittedStandard, standard::support::Geometry};
use crate::inference::models::qwen4exp::{cache, files::Files, forward::{self, Source}, ple};
use crate::setup::ServeDefaultsV2;
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use plan::{Profile, Terms, Weights};
use serde::Serialize;
use std::{path::Path, sync::Arc};

/// Left free for the system and other programs.
fn reserve(physical: u64) -> u64 {
    (physical / 8).min(16 << 30)
}
/// The least context hf2q chooses, and the least that images and a draft may
/// leave: a coding agent needs the room more than either.
const LEAST: usize = 8192;
const ENOUGH: usize = 65_536;
/// Start of the line that tells why there are no images.
const IMAGES_OFF: &str = "Images: off; ";
const WITHHELD: &str =
    "Qwen4 cannot share a server with other models yet; start it on its own with `hf2q serve --model <file>`";

/// Whether this operand names a local Qwen4 model. Every other operand,
/// readable or not, keeps its ordinary route and its ordinary error.
pub(super) fn claims(path: &Path) -> bool {
    if crate::core::split_artifact::is_split_document_path(path) {
        return crate::core::split_artifact::resolve_split_bundle(path)
            .is_ok_and(|b| b.is_some_and(|b| b.manifest().text.architecture == QWEN4));
    }
    path.is_file()
        && crate::inference::gguf_storage::published(path)
            .is_ok_and(|file| file.metadata_string("general.architecture") == Some(QWEN4))
}

const QWEN4: &str = crate::arch::entries::qwen4exp::ENTRY.arch;

/// The table is read from SSD on demand unless the operator chose otherwise.
pub(super) fn select(model: &Path, placement: &mut Option<ple::Placement>) {
    if placement.is_none() && claims(model) {
        *placement = Some(ple::Placement::SsdPrefetch);
    }
}

// The multi-model server has no Qwen4 worker. A split document must not
// turn into a hit under an unrelated quant key or reach auto-conversion.
pub(super) fn require_ordinary_document(path: &Path) -> Result<()> {
    if let Some(bundle) = crate::core::split_artifact::resolve_split_bundle(path)? {
        require_ordinary_arch(Some(&bundle.manifest().text.architecture))?;
    }
    Ok(())
}

// The native header, not the file name or the public descriptor, is the
// final authority before planning victims or resolving a drafter.
pub(crate) fn require_ordinary_arch(arch: Option<&str>) -> Result<()> {
    ensure!(
        arch != Some(QWEN4),
        "{WITHHELD}"
    );
    if arch == Some(crate::arch::entries::inkling2_loop::ENTRY.arch) {
        super::api::inkling::check_gate()?;
    }
    Ok(())
}

pub(super) fn ordinary_body_bytes(path: &Path) -> Result<u64> {
    ordinary_header(path).map(|(_, bytes)| bytes)
}

pub(super) fn ordinary_header(path: &Path) -> Result<(mlx_native::gguf::GgufFile, u64)> {
    use crate::inference::gguf_storage;
    let header = gguf_storage::open(path)
        .with_context(|| format!("open GGUF storage for {}", path.display()))?;
    require_ordinary_arch(header.metadata_string("general.architecture"))?;
    let bytes = gguf_storage::body_bytes(&header)?;
    Ok((header, bytes))
}

#[derive(Debug, Serialize)]
struct Limits {
    live: ple::Capacity,
    reserve: u64,
    other_process_commitments: u64,
    pool_remaining: u64,
    host_remaining: u64,
    working_set_remaining: u64,
    effective_peak_limit: u64,
    kv_ceiling: Option<u64>,
}

impl Limits {
    fn new(live: ple::Capacity, other: u64, pool: Option<u64>, kv_ceiling: Option<u64>) -> Self {
        // The process ledger includes promises not yet materialized. As for
        // other families, do not guess how much overlaps the live readings.
        let reserve = reserve(live.physical_bytes);
        let host_remaining = live
            .physical_bytes
            .min(live.available_bytes)
            .saturating_sub(reserve)
            .saturating_sub(other);
        let working_set_remaining = live
            .recommended_bytes
            .saturating_sub(live.allocated_bytes)
            .saturating_sub(other);
        let pool_remaining =
            pool.unwrap_or_else(|| LoadedPool::configured_budget(live.physical_bytes));
        Self {
            live,
            reserve,
            other_process_commitments: other,
            pool_remaining,
            host_remaining,
            working_set_remaining,
            effective_peak_limit: host_remaining
                .min(working_set_remaining)
                .min(pool_remaining),
            kv_ceiling,
        }
    }

    fn refusal(&self, terms: &Terms) -> Option<&'static str> {
        // Charge the full unified peak (which includes the Metal subset)
        // against the working-set bound, not just device allocations.
        if self
            .kv_ceiling
            .is_some_and(|cap| terms.all_slots_committed > cap)
        {
            Some("all slots exceed the aggregate KV cache budget")
        } else if terms.largest_buffer > self.live.max_buffer_bytes {
            Some("individual allocation exceeds Metal maxBufferLength")
        } else if terms.peak > self.host_remaining {
            Some("peak exceeds available unified memory after reserve and other commitments")
        } else if terms.peak > self.working_set_remaining {
            Some("peak exceeds what macOS lets the GPU use")
        } else if terms.peak > self.pool_remaining {
            Some("peak exceeds the remaining model pool budget")
        } else {
            None
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct Decision {
    context_per_slot: usize,
    slots: u32,
    limits: Limits,
    bytes: Terms,
    /// Why this is less than what was wanted.
    reduced: Option<String>,
}

#[derive(Debug)]
struct Refused {
    reason: &'static str,
    decision: Decision,
}

const GIB: f64 = (1_u64 << 30) as f64;

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = &self.decision;
        write!(
            f,
            "not enough memory for Qwen4 with {} tokens of context x {}: it needs {:.1} GiB and can use {:.1} GiB now ({})",
            d.context_per_slot,
            d.slots,
            d.bytes.peak as f64 / GIB,
            d.limits.effective_peak_limit as f64 / GIB,
            self.reason
        )
    }
}

impl std::error::Error for Refused {}

impl Refused {
    fn over_kv_budget(&self) -> bool {
        self.decision.limits.kv_ceiling.is_some_and(|cap| self.decision.bytes.all_slots_committed > cap)
    }

    fn reduced(&self) -> String {
        let (d, limits) = (&self.decision, &self.decision.limits);
        let limit = limits.effective_peak_limit;
        let mut need = d.bytes.peak;
        let why = if self.over_kv_budget() {
            need = d.bytes.all_slots_committed;
            ", more than --kv-cache-budget allows".to_owned()
        } else if need <= limit {
            ", with a buffer larger than macOS allows".to_owned()
        } else if limit == limits.host_remaining {
            format!(", and {} of memory is free for it now", gib(limit))
        } else if limit == limits.working_set_remaining {
            format!(", and macOS lets the GPU use {}", gib(limit))
        } else {
            format!(", and the memory budget for models leaves {}", gib(limit))
        };
        format!(
            "Reduced from {} conversation(s) with {} tokens each: that needs {}{why}",
            d.slots, d.context_per_slot, gib(need)
        )
    }

    fn without_images(&self) -> String {
        let (limits, peak) = (&self.decision.limits, self.decision.bytes.peak);
        let limit = limits.effective_peak_limit;
        // Rounded up, so that this much is enough.
        let more = (peak.saturating_sub(limit) as f64 / GIB * 10.0).ceil() / 10.0;
        let what = if limit == limits.host_remaining {
            "more free memory"
        } else if limit == limits.working_set_remaining {
            "more than macOS lets the GPU use"
        } else {
            "more than the memory budget for models"
        };
        format!("the projector does not fit in memory beside this model; images need {more:.1} GiB {what}, with a context of {} tokens", self.decision.context_per_slot)
    }
}

struct Candidate<'a> {
    profile: Profile<'a>,
}

impl Candidate<'_> {
    fn reserve(
        &self,
        ledger: &Arc<Ledger>,
        path: &Path,
        pool_remaining: Option<u64>,
        mut sample: impl FnMut() -> Result<ple::Capacity>,
    ) -> Result<(Decision, Reservation)> {
        ledger.admit(path, |other| {
            let live = sample()?;
            let limits = Limits::new(live, other, pool_remaining, self.profile.kv_limit);
            let limit = usize::try_from(limits.effective_peak_limit)?;
            let budget = live.budget(0).cap(limit, limit);
            let (bytes, commitment) = self.profile.charge(budget, live.page)?;
            let refusal = limits.refusal(&bytes);
            let decision = Decision {
                context_per_slot: self.profile.context,
                slots: self.profile.slots,
                limits,
                bytes,
                reduced: None,
            };
            if let Some(reason) = refusal {
                return Err(Refused { reason, decision }.into());
            }
            Ok((decision, commitment))
        })
    }
}

/// Judge the `--glp` file before anything is stopped or loaded for it, and
/// name its exact revision, so that a later load needs no lookup.
pub(super) fn check_glp(files: &Files, config: &mut EngineConfig) -> Result<Option<String>> {
    let Some(reference) = &config.glp_reference else {
        return Ok(None);
    };
    let glp = glp::check(reference, files.text())?;
    steering(&glp, files, config)?;
    config.glp_reference = Some(glp.exact(reference));
    Ok(Some(glp.source))
}

fn steering(glp: &glp::discovery::Glp, files: &Files, config: &EngineConfig) -> Result<AdmittedStandard> {
    let model = Geometry::of(files.text())?.context("Qwen4 geometry")?;
    AdmittedStandard::admit(&glp.bytes, config.glp_alpha, &model)
        .with_context(|| format!("GLP file {}", glp.source))
}

fn validate_options(config: &EngineConfig) -> Result<()> {
    ensure!(config.operator_model_path.is_none() && config.config_path.is_none()
            && config.tokenizer_path.is_none() && config.dwq_overlay_path.is_none()
            && config.kv_graft_path.is_none(),
        "Qwen4 does not support --config, --tokenizer, DWQ overlays or --kv-graft yet");
    let request = std::env::var(dflash2_policy::DFLASH2_ENV).ok();
    ensure!(
        dflash2_policy::parse_policy(request.as_deref()).map_err(anyhow::Error::msg)?
            != dflash2_policy::PolicyRequest::Required
            && std::env::var_os(dflash2_policy::DFLASH2_CONFIG_ENV).is_none()
            && std::env::var_os(dflash2_policy::DFLASH2_WEIGHTS_ENV).is_none(),
        "hf2q cannot use a DFlash drafter with Qwen4 yet; unset HF2Q_DFLASH2 and its file settings"
    );
    Ok(())
}

fn requested_slots(config: &EngineConfig) -> u32 {
    match config.engine_mode {
        EngineMode::SerialFifo => 1,
        EngineMode::SlotAware { max_slots } => max_slots,
    }
}

/// Which of the operator's settings are fixed and which hf2q may lower.
#[derive(Clone, Copy)]
struct Fixed {
    context: bool,
    slots: bool,
}

/// Contexts and slot counts to try, best first. Coding agents need long
/// contexts more than parallel ones, so slots are given up before 128K is.
fn attempts(context: usize, slots: u32, fixed: Fixed, shortest: usize) -> Vec<(usize, u32)> {
    const AMPLE: usize = 131_072;
    let contexts: Vec<_> = std::iter::successors(Some(context), |&n| {
        (!fixed.context && n > shortest).then_some((n / 2).max(shortest))
    })
    .collect();
    let least = if fixed.slots { slots } else { 1 };
    let ample = contexts.partition_point(|&n| n >= AMPLE);
    let mut list = Vec::new();
    for slots in (least..=slots).rev() {
        list.extend(contexts[..ample].iter().map(|&n| (n, slots)));
    }
    for &n in &contexts[ample..] {
        // A small context that was asked for keeps its slots if they fit.
        let most = if fixed.context { slots } else { least };
        list.extend((least..=most).rev().map(|slots| (n, slots)));
    }
    list
}

fn admit(
    files: &Arc<Files>,
    path: &Path,
    config: &EngineConfig,
    fixed: Fixed,
    pool: Option<u64>,
    shortest: usize,
) -> Result<(Decision, Reservation)> {
    validate_options(config)?;
    let context = operator_settings::resolve_context_for_gguf(files.text(), config.requested_context)
        .map_err(anyhow::Error::msg)?;
    let cache = plan::geometry(files.descriptor())?;
    let table = ple::Descriptor::from_set(files)?;
    // sysconf returns a process-wide page size; sample mutable limits inside
    // Ledger::admit, after the teardown wait and on every competing admission.
    let device = MlxDevice::new()?;
    let matrix_units = forward::matrix_units(&device);
    let (weights, open) = Weights::new(files, matrix_units)?;
    let physical = ple::Capacity::read(Some(&device))?.physical_bytes;
    let parked = config
        .slot_spill_budget_bytes
        .unwrap_or(operator_settings::DEFAULT_SLOT_SPILL_BUDGET_BYTES.min(physical / 16));
    // The rest is borrowed from slots that are not full, see `Conversations`.
    let stash = parked - parked / 4;
    let media = |slots| files.projector().map_or(0, |_| {
        use crate::inference::vision::qwen4::{largest_picture, PATCH_BYTES};
        let most = largest_picture(physical);
        super::api::qwen4::media_memory(most, slots) + most as u64 * PATCH_BYTES
    });
    let mut wanted = None;
    let mut last = None;
    for (context, slots) in attempts(
        context.effective_tokens as usize,
        requested_slots(config),
        fixed,
        shortest,
    ) {
        // A shorter context costs more than a slower draft, and that more than
        // smaller windows.
        let long = matrix_units && context > forward::WINDOW;
        let several = long && slots > 1;
        // Parked conversations also borrow from slots that are not full, so
        // workspaces may take most of what is set aside for them alone before
        // less free memory changes how prompts are read.
        let most = stash - stash / 4;
        let mut windows = vec![(forward::WINDOW, false, 0)];
        if several {
            windows.insert(0, (forward::WINDOW, true, most.min(plan::BESIDE)));
        }
        if long {
            windows.insert(0, (forward::LONG, several, most));
            windows.insert(0, (forward::LONG, several, 0));
        }
        // Conversations are rarely all full. What they leave has room for the
        // unpacked matrices, before anything is given up for these. The start
        // itself takes one small conversation.
        let spare = u64::from(slots) * cache.bytes(context, true)?.total()? as u64;
        let small = cache.bytes(context.min(32 << 10), true)?.total()? as u64;
        let borrowed = if 2 * (open + small) <= spare { open } else { 0 };
        let choices = weights.iter().enumerate().flat_map(|(i, &w)| {
            let first = i == 0 && borrowed != 0;
            let w = Weights { borrowed: if first { 0 } else { borrowed }, ..w };
            windows[..if first { 1 } else { windows.len() }].iter().map(move |&n| (w, n))
        });
        for (weights, (window, parts, lent)) in choices {
            let candidate = Candidate {
                profile: Profile {
                    weights,
                    table: &table,
                    cache: &cache,
                    placement: config
                        .experimental_qwen4_ple
                        .unwrap_or(ple::Placement::SsdPrefetch),
                    context,
                    slots,
                    kv_limit: config.kv_cache_budget_bytes.filter(|n| *n != 0),
                    media: media(slots as usize),
                    stash: stash - lent,
                    parked,
                    matrix_units,
                    window,
                    parts,
                },
            };
            match candidate.reserve(resident_memory::process(), path, pool, || {
                ple::Capacity::read(Some(&device))
            }) {
                Ok((mut decision, reservation)) => {
                    decision.reduced = wanted
                        .filter(|(shape, _)| *shape != (context, slots))
                        .map(|(_, reason)| reason);
                    // The start message is from an earlier look at the memory.
                    if pool.is_some() && several && !parts {
                        tracing::warn!(
                            "Little memory is free: while other agents write, long prompts are read {} tokens at a time",
                            forward::PIECE
                        );
                    }
                    return Ok((decision, reservation));
                }
                Err(error) => {
                    // The smallest need for what was wanted, tried last.
                    let shape = (context, slots);
                    if let Some(refused) = error
                        .downcast_ref::<Refused>()
                        .filter(|_| wanted.as_ref().is_none_or(|(first, _)| *first == shape))
                    {
                        wanted = Some((shape, refused.reduced()));
                    }
                    last = Some(error);
                }
            }
        }
    }
    Err(last.context("no Qwen4 slot requested")?)
}

/// A draft in a file of its own, or a projector that hf2q found by itself,
/// must not stop a model that fits without it.
fn fit(
    files: Files,
    path: &Path,
    config: &EngineConfig,
    fixed: Fixed,
    images_asked_for: bool,
    notes: &mut Vec<String>,
) -> Result<(Arc<Files>, Decision, Reservation)> {
    let fitted = fit_any(files, path, config, fixed, images_asked_for, notes)?;
    if images_asked_for && fitted.0.projector().is_none() {
        let i = notes.iter().position(|note| note.starts_with(IMAGES_OFF)).context("no reason for images")?;
        let reason = notes.remove(i);
        anyhow::bail!("{}; without --mmproj the model starts", &reason[IMAGES_OFF.len()..]);
    }
    Ok(fitted)
}

fn fit_any(
    mut files: Files,
    path: &Path,
    config: &EngineConfig,
    fixed: Fixed,
    images_asked_for: bool,
    notes: &mut Vec<String>,
) -> Result<(Arc<Files>, Decision, Reservation)> {
    let own = |files: Arc<Files>| Arc::into_inner(files).context("Qwen4 files are in use");
    // Whoever limits the KV cache wants a short context whatever else runs.
    let enough = config.kv_cache_budget_bytes.filter(|n| *n != 0).map_or(ENOUGH, |_| LEAST);
    let mut shortest = if files.projector().is_some() && !images_asked_for { enough } else { LEAST };
    let mut asked = None;
    loop {
        let mut draft = files.drop_draft();
        let mut tight = None;
        if let Some(file) = draft.take() {
            let shared = Arc::new(files.with_draft(file)?);
            match admit(&shared, path, config, fixed, None, enough) {
                Ok((decision, reservation)) => return Ok((shared, decision, reservation)),
                Err(error) => tight = Some(error.downcast::<Refused>()?),
            }
            files = own(shared)?;
            draft = files.drop_draft();
        }
        let shared = Arc::new(files);
        let refused = match admit(&shared, path, config, fixed, None, shortest) {
            Ok((decision, reservation)) => {
                if let Some(tight) = tight {
                    notes.retain(|note| !note.starts_with("Drafting:"));
                    notes.push(format!(
                        "Drafting: off; the draft (MTP) block does not fit in {} with {} tokens of context; without it the context is {} tokens",
                        if tight.over_kv_budget() { "the KV cache budget" } else { "memory" },
                        tight.decision.context_per_slot,
                        decision.context_per_slot
                    ));
                }
                return Ok((shared, decision, reservation));
            }
            Err(error) => error.downcast::<Refused>()?,
        };
        files = own(shared)?;
        // Only a lack of memory can be helped by leaving the images out.
        if files.projector().is_none()
            || refused.decision.bytes.peak <= refused.decision.limits.effective_peak_limit
            || refused.over_kv_budget()
        {
            // With --mmproj, name what the images need too.
            return Err(asked.unwrap_or(refused).into());
        }
        let reason = refused.without_images();
        asked = Some(refused).filter(|_| images_asked_for);
        notes.retain(|note| !note.starts_with("Images:"));
        notes.insert(0, format!("{IMAGES_OFF}{reason}"));
        files = files.with_projector(None);
        if let Some(draft) = draft {
            files = files.with_draft(draft)?;
        }
        shortest = LEAST;
    }
}

fn resolve(
    args: &cli::ServePlanningArgs,
    defaults: Option<&ServeDefaultsV2>,
    lcp: Option<&str>,
) -> Result<(EngineConfig, Fixed)> {
    let settings =
        operator_settings::resolve_kv_persist_budget(
            args.kv_persist_budget.as_deref(),
            defaults,
            args.kv_persist_path.as_deref(),
        )
        .map_err(anyhow::Error::msg)?;
    operator_settings::validate_kv_persist_plan(args.kv_persist_path.as_deref(), settings)
        .map_err(anyhow::Error::msg)?;
    let fixed = Fixed {
        context: args.ctx.is_some(),
        slots: args.max_slots.is_some(),
    };
    let spill =
        operator_settings::resolve_slot_spill_budget(args.slot_spill_budget.as_deref(), defaults)
            .map_err(anyhow::Error::msg)?;
    let config = EngineConfig {
        experimental_qwen4_ple: args.experimental_qwen4_ple,
        requested_context: operator_settings::requested_context(args.ctx, defaults)
            .map_err(anyhow::Error::msg)?,
        engine_mode: operator_settings::resolve_scheduler(args, defaults)
            .map_err(anyhow::Error::msg)?,
        kv_cache_budget_bytes: operator_settings::resolve_kv_cache_budget(
            args.kv_cache_budget.as_deref(),
            defaults,
        )
        .map_err(anyhow::Error::msg)?
        .bytes,
        lcp_resume_budget: operator_settings::resolve_lcp_resume_budget(lcp, defaults)
            .map_err(anyhow::Error::msg)?
            .budget,
        slot_spill_budget_bytes: Some(spill)
            .filter(|s| s.origin != operator_settings::SettingOrigin::BuiltIn)
            .map(|s| s.bytes),
        kv_persist_dir: args.kv_persist_path.clone(),
        kv_persist_budget_bytes: settings.bytes.unwrap_or_default(),
        ..EngineConfig::default()
    };
    Ok((config, fixed))
}

/// The runtime has four lanes.
fn fit_slots(config: &mut EngineConfig) -> Option<&'static str> {
    match &mut config.engine_mode {
        EngineMode::SlotAware { max_slots } if *max_slots > 4 => {
            *max_slots = 4;
            Some("Qwen4 runs up to 4 conversations at once; using 4 slots.")
        }
        _ => None,
    }
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB)
}

/// Bytes per storage type of the main model, largest first.
fn storage(files: &Files) -> (Vec<(String, u64)>, String) {
    let text = files.text();
    let mut types = std::collections::BTreeMap::<String, u64>::new();
    let mut table = "none in this model".to_string();
    for name in text.tensor_names() {
        let Some(info) = text.tensor_info(name) else { continue };
        if name == ple::TABLE {
            table = format!("{:?}, {}, read from SSD as needed", info.ggml_type, gib(info.byte_len as u64));
        } else {
            *types.entry(format!("{:?}", info.ggml_type)).or_default() += info.byte_len as u64;
        }
    }
    let mut types: Vec<_> = types.into_iter().collect();
    types.sort_by_key(|(_, bytes)| std::cmp::Reverse(*bytes));
    (types, table)
}

pub(super) fn quant(files: &Files) -> String {
    storage(files).0.swap_remove(0).0
}

pub(crate) fn describe(files: &Files) -> String {
    let (types, table) = storage(files);
    let types: Vec<_> = types
        .iter()
        .map(|(ty, bytes)| format!("{ty} {}", gib(*bytes)))
        .collect();
    let down = files.text().tensor_info("blk.0.ffn_down_exps.weight");
    let experts = down.map_or(0, |info| info.shape.iter().product::<usize>() / (2048 * 512));
    let from = crate::inference::gguf_storage::joined_table(files.text())
        .map_or(String::new(), |path| format!(", in {}", path.display()));
    format!(
        "Architecture: {QWEN4} (Qwen4-35B-A3B: 40 layers, {experts} experts)\n\
         Files: {} text GGUF, {} tensors\n\
         Weights: {}\n\
         N-gram table: {table}{from}",
        files.text().shard_count(),
        files.text().tensor_count(),
        types.join(", "),
    )
}

pub(super) fn info(args: &cli::InfoArgs, defaults: Option<&ServeDefaultsV2>) -> Result<()> {
    println!("Model Information\nModel: {}", args.model.display());
    let result = (|| {
        args.validate_experimental_modifiers()?;
        let companions::Found { files, mut notes } = open(&args.model, args.mmproj.as_deref())?;
        println!("{}", describe(&files));
        if let Some(directory) = &args.planning.kv_persist_path {
            let budget = operator_settings::resolve_kv_persist_budget(
                args.planning.kv_persist_budget.as_deref(),
                defaults,
                Some(directory),
            )
            .map_err(anyhow::Error::msg)?;
            println!(
                "{}",
                operator_settings::describe_kv_persist(directory, budget)
            );
        }
        let (mut config, fixed) =
            resolve(&args.planning, defaults, args.lcp_resume_budget.as_deref())?;
        if let Some(note) = fit_slots(&mut config) {
            println!("{note}");
        }
        config.glp_reference.clone_from(&args.glp);
        config.glp_alpha = args.glp_alpha;
        if let Some(glp) = check_glp(&files, &mut config)? {
            notes.push(format!("GLP: {glp} runs on this model"));
        }
        let fitted = fit(files, &args.model, &config, fixed, args.mmproj.is_some(), &mut notes);
        for note in notes {
            println!("{note}");
        }
        let (_, decision, _) = fitted?;
        println!("{}", decision.summary());
        Ok(())
    })();
    match &result {
        Ok(()) => println!("Serve support: ready"),
        Err(error) => println!("Serve support: rejected — {error:#}"),
    }
    result
}

impl Decision {
    fn summary(&self) -> String {
        let offer = super::speed_line::offer(false, Some(self.context_per_slot), self.slots);
        format!("Context: {offer}\n{}", self.memory())
    }

    /// What `serve` says beside its offer.
    fn memory(&self) -> String {
        let reduced = self.reduced.as_ref().map_or(String::new(), |line| format!("\n{line}"));
        let beside = match self.slots {
            1 => String::new(),
            _ => format!(
                "\nWhile other agents write, long prompts are read {} tokens at a time",
                if self.bytes.parts { forward::WINDOW } else { forward::PIECE }
            ),
        };
        format!(
            "Memory: {} reserved of {} available{beside}{reduced}",
            gib(self.bytes.peak),
            gib(self.limits.effective_peak_limit),
        )
    }

    /// Load later with exactly what was admitted now.
    fn pin(&self, config: &mut EngineConfig) {
        config.requested_context = Some(operator_settings::RequestedContext {
            tokens: self.context_per_slot as u32,
            origin: operator_settings::SettingOrigin::Cli,
        });
        if let EngineMode::SlotAware { max_slots } = &mut config.engine_mode {
            *max_slots = self.slots;
        }
    }
}

/// Native weights are mapped on the owning thread after a fresh L2 decision.
/// Only the admission owner constructs these budgets.
pub(super) struct Runtime {
    pub archive: Option<cache::Archive>,
    pub glp: Option<AdmittedStandard>,
    pub source: Source,
    pub context: usize,
    pub slots: usize,
    pub ple: ple::Charge,
    pub parts: bool,
    pub weights: usize,
    /// More of them, in memory that the slots do not use yet.
    pub borrowed: usize,
    pub committed: usize,
    pub pending: usize,
    /// Memory for conversations that no slot holds.
    pub stash: usize,
    /// The most of it while the slots are not full.
    pub parked: usize,
    pub peak: u64,
    pub reservation: Reservation,
}

#[cfg(target_os = "macos")]
impl Drop for Runtime {
    fn drop(&mut self) {
        // Worker locals (including the device) are gone; the reservation
        // still holds. Never credit hinted bytes to the next admission.
        if let Err(error) = self.source.retire_weights() {
            tracing::warn!(%error, "Qwen4 weight retirement hint failed");
        }
    }
}

pub(super) fn activate(
    files: Arc<Files>,
    path: &Path,
    config: &EngineConfig,
    pool: u64,
) -> Result<Runtime> {
    let fixed = Fixed { context: true, slots: true };
    // The file may have changed since the server started, so judge it again.
    let glp = match &config.glp_reference {
        Some(reference) => Some(steering(&glp::admit(reference, files.text())?, &files, config)?),
        None => None,
    };
    let (decision, reservation) = admit(&files, path, config, fixed, Some(pool), LEAST)?;
    let mut runtime = runtime(decision, reservation, files)?;
    runtime.glp = glp;
    if let Some(root) = &config.kv_persist_dir {
        let directory = crate::core::bounded_file::StableDirectory::create_and_open(root)?;
        let budget = match config.kv_persist_budget_bytes {
            0 => u64::MAX,
            n => n,
        };
        runtime.archive = Some(cache::Archive::open(
            directory.canonical_path(),
            budget,
        )?);
    }
    Ok(runtime)
}

fn runtime(decision: Decision, reservation: Reservation, files: Arc<Files>) -> Result<Runtime> {
    let terms = decision.bytes;
    let slot = terms.per_slot;
    Ok(Runtime {
        archive: None,
        glp: None,
        source: Source::new(files)?,
        context: decision.context_per_slot,
        slots: decision.slots as usize,
        ple: terms.ple,
        parts: terms.parts,
        weights: terms.weights.body as usize,
        borrowed: terms.weights.borrowed as usize,
        committed: slot.committed as usize,
        pending: slot.window_payload as usize,
        stash: terms.provisional.stash as usize,
        parked: terms.provisional.parked as usize,
        peak: terms.peak,
        reservation,
    })
}
