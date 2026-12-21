//! ADR-069 L2/E3. The exact paired family has its own pool keys; ordinary
//! GGUF quant selection must never select or evict a Qwen4 runtime.
mod hub;
mod launch;
mod plan;
#[cfg(test)]
mod tests;

pub(super) use launch::{generate, serve};
pub(super) use plan::{ancestor_cut, image_staging};

use super::api::engine::EngineMode;
use super::multi_model::{EngineConfig, LoadedPool};
use super::resident_memory::{self, Commitment, Ledger, Reservation};
use super::{dflash2_policy, operator_settings};
use crate::cli;
use crate::convert::arch::qwen4exp::VerifiedSet;
use crate::inference::models::qwen4exp::{cache, mtp, ple};
use crate::models::vit::qwen4::{Pair, Profile as VisionProfile};
use crate::setup::ServeDefaultsV2;
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use plan::{Profile, Terms, Weights};
use serde::Serialize;
use std::{path::Path, sync::Arc};

// Frozen B3 bounds (scripts/fixtures/adr069-gates.json). A smaller live limit
// always wins. Neither the system wired limit nor the Metal policy is changed.
const WORKING_SET_MAX: u64 = 115_448_725_504;
const RESERVE: u64 = 16 << 30;
const SCHEMA: &str = "hf2q.qwen4exp.admission.v1";
const WITHHELD: &str =
    "Qwen4 execution withheld on ordinary routes; use --experimental-qwen4-ple with HF2Q_UNSAFE_EXPERIMENTS=1";

// Ordinary server templates have no PLE selection. A split document must
// not turn into a hit under an unrelated quant key or reach auto-conversion.
pub(super) fn require_ordinary_document(path: &Path) -> Result<()> {
    if let Some(raw) = path.to_str() {
        let repo = raw.split(':').next().unwrap_or(raw);
        ensure!(
            repo != crate::input::hf_download::qwen4::REPOSITORY,
            "{WITHHELD}"
        );
    }
    if let Some(bundle) = crate::core::split_artifact::resolve_split_bundle(path)? {
        require_ordinary_arch(Some(&bundle.manifest().text.architecture))?;
    }
    Ok(())
}

// The native header, not the file name or the public descriptor, is the
// final authority before planning victims or resolving a drafter.
pub(super) fn require_ordinary_arch(arch: Option<&str>) -> Result<()> {
    ensure!(
        arch != Some(crate::arch::entries::qwen4exp::ENTRY.arch),
        "{WITHHELD}"
    );
    Ok(())
}

pub(super) fn ordinary_body_bytes(path: &Path) -> Result<u64> {
    use crate::inference::gguf_storage;
    let header = gguf_storage::open(path)
        .with_context(|| format!("open GGUF storage for {}", path.display()))?;
    require_ordinary_arch(header.metadata_string("general.architecture"))?;
    gguf_storage::body_bytes(&header)
}

#[derive(Debug, Serialize)]
struct Limits {
    live: ple::Capacity,
    reserve: u64,
    frozen_working_set_max: u64,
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
        let host_remaining = live
            .physical_bytes
            .min(live.available_bytes)
            .saturating_sub(RESERVE)
            .saturating_sub(other);
        let working_set_remaining = live
            .recommended_bytes
            .min(WORKING_SET_MAX)
            .saturating_sub(live.allocated_bytes)
            .saturating_sub(other);
        let pool_remaining =
            pool.unwrap_or_else(|| LoadedPool::configured_budget(live.physical_bytes));
        Self {
            live,
            reserve: RESERVE,
            frozen_working_set_max: WORKING_SET_MAX,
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
            Some("peak exceeds the live or B3 working-set limit")
        } else if terms.peak > self.pool_remaining {
            Some("peak exceeds the remaining model pool budget")
        } else {
            None
        }
    }
}

#[derive(Debug, Serialize)]
struct Decision {
    profile: String,
    projector_sha256: String,
    context_per_slot: usize,
    slots: u32,
    limits: Limits,
    bytes: Terms,
}

/// A successful reservation is not a measured high-water or runtime verdict.
/// Only this opt-in surface prints the receipt. Ordinary info keeps its text
/// contract and does not initialize Metal.
#[derive(Debug, Serialize)]
struct Report {
    schema: &'static str,
    admitted: bool,
    qualified: bool,
    runtime: &'static str,
    refusal: Option<String>,
    decision: Option<Decision>,
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&serde_json::to_string(self).map_err(|_| std::fmt::Error)?)
    }
}

impl std::error::Error for Report {}

impl Report {
    fn rejected(error: anyhow::Error) -> Self {
        error.downcast::<Self>().unwrap_or_else(|error| Self {
            schema: SCHEMA,
            admitted: false,
            qualified: false,
            runtime: WITHHELD,
            refusal: Some(format!("{error:#}")),
            decision: None,
        })
    }

    fn print(self) -> Result<()> {
        println!("{self}");
        if let Some(reason) = self.refusal {
            anyhow::bail!("Qwen4 preflight refused: {reason}");
        }
        Ok(())
    }
}

struct Candidate<'a> {
    profile: Profile<'a>,
    name: &'a str,
    projector: &'a str,
}

impl Candidate<'_> {
    fn reserve(
        &self,
        ledger: &Arc<Ledger>,
        path: &Path,
        pool_remaining: Option<u64>,
        mut sample: impl FnMut() -> Result<ple::Capacity>,
    ) -> Result<(Report, Reservation)> {
        ledger.admit(path, |other| {
            let live = sample()?;
            let limits = Limits::new(live, other, pool_remaining, self.profile.kv_limit);
            let limit = usize::try_from(limits.effective_peak_limit)?;
            let budget = live.budget(0).cap(limit, limit);
            let (bytes, commitment) = self.profile.charge(budget, live.page)?;
            let refusal = limits.refusal(&bytes);
            let report = Report {
                schema: SCHEMA,
                admitted: refusal.is_none(),
                qualified: false,
                runtime: WITHHELD,
                refusal: refusal.map(str::to_owned),
                decision: Some(Decision {
                    profile: self.name.to_owned(),
                    projector_sha256: self.projector.to_owned(),
                    context_per_slot: self.profile.context,
                    slots: self.profile.slots,
                    limits,
                    bytes,
                }),
            };
            if !report.admitted {
                return Err(report.into());
            }
            Ok((report, commitment))
        })
    }
}

fn validate(path: &Path, config: &EngineConfig) -> Result<ple::Placement> {
    let placement = config
        .experimental_qwen4_ple
        .context("explicit Qwen4 PLE placement required")?;
    ensure!(
        crate::core::split_artifact::is_split_document_path(path) && path.is_file(),
        "Qwen4 preflight requires a local .hf2q.json document; no repository downloads"
    );
    validate_options(config)?;
    Ok(placement)
}

fn archive_key(root: &Path) -> Result<[u8; 32]> {
    let path = std::env::var_os("HF2Q_QWEN4_ARCHIVE_KEY_FILE")
        .filter(|p| !p.is_empty())
        .context("Qwen4 --kv-persist requires HF2Q_QWEN4_ARCHIVE_KEY_FILE")?;
    let key = Path::new(&path);
    let bytes = crate::core::bounded_file::read_bounded_regular_nofollow(key, 32)
        .context("cannot read Qwen4 archive key")?
        .context("missing Qwen4 archive key")?;
    let key_bytes: [u8; 32] = bytes
        .as_slice()
        .try_into()
        .context("expected a 32-byte Qwen4 archive key")?;
    ensure!(key_bytes != [0; 32], "empty Qwen4 archive key");
    // Preflight must not create the cache. Activation checks again against
    // the opened directory before binding the key to the worker.
    if root.try_exists()? {
        ensure!(
            !key.canonicalize()?.starts_with(root.canonicalize()?),
            "keep the Qwen4 archive key outside --kv-persist"
        );
    }
    Ok(key_bytes)
}

fn validate_options(config: &EngineConfig) -> Result<()> {
    ensure!(config.operator_model_path.is_none() && config.config_path.is_none()
            && config.tokenizer_path.is_none() && config.dwq_overlay_path.is_none()
            && config.glp_reference.is_none() && config.glp_alpha.is_none()
            && config.kv_graft_path.is_none(),
        "Qwen4 C2 requires paired BF16 without --config, --tokenizer, DWQ overlays, --glp or --kv-graft");
    if let Some(root) = &config.kv_persist_dir {
        archive_key(root)?;
    }
    let request = std::env::var(dflash2_policy::DFLASH2_ENV).ok();
    ensure!(
        dflash2_policy::parse_policy(request.as_deref()).map_err(anyhow::Error::msg)?
            != dflash2_policy::PolicyRequest::Required
            && std::env::var_os(dflash2_policy::DFLASH2_CONFIG_ENV).is_none()
            && std::env::var_os(dflash2_policy::DFLASH2_WEIGHTS_ENV).is_none(),
        "Qwen4 C2 admits only the pinned native MTP, not an external drafter"
    );
    Ok(())
}

fn evaluate(path: &Path, config: &EngineConfig, pool: Option<u64>, images: bool) -> Result<Report> {
    let (report, _, _) = admit(path, config, pool, images)?;
    Ok(report)
}

fn requested_slots(config: &EngineConfig) -> u32 {
    match config.engine_mode {
        EngineMode::SerialFifo => 1,
        EngineMode::SlotAware { max_slots } => max_slots,
    }
}

fn admit(
    path: &Path,
    config: &EngineConfig,
    pool: Option<u64>,
    images: bool,
) -> Result<(Report, Reservation, Arc<VerifiedSet>)> {
    let placement = validate(path, config)?;
    let set = Arc::new(VerifiedSet::open(path)?);
    let projector = set
        .text()
        .metadata_string(crate::core::provenance::KEY_MMPROJ_SHA256)
        .context("Qwen4 admission requires the paired C2 projector")?;
    let context = operator_settings::resolve_context_for_gguf(set.text(), config.requested_context)
        .map_err(anyhow::Error::msg)?;
    let draft = mtp::Source::from_verified(Arc::clone(&set))?;
    let cache = plan::geometry(draft.descriptor())?;
    let table = ple::Descriptor::from_set(&set)?;
    // Query the native device only after the immutable set and routes pass.
    // sysconf returns a process-wide page size; sample mutable limits inside
    // Ledger::admit, after the teardown wait and on every competing admission.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
    ensure!(page.is_power_of_two(), "invalid host page size");
    let candidate = Candidate {
        name: &draft.descriptor().profile,
        projector,
        profile: Profile {
            weights: Weights::from_set(&set, &draft, page)?,
            images: if images {
                let file = set.projector().context("missing Qwen4 image projector")?;
                // V1 stores every BF16 tensor widened to F32. Rounding each
                // stem half separately also covers the single combined plane.
                let mut widened = 0u64;
                for name in file.tensor_names() {
                    let info = file
                        .tensor_info(name)
                        .context("missing Qwen4 visual weight")?;
                    widened += (2 * info.byte_len).next_multiple_of(page) as u64;
                }
                ensure!(
                    widened <= 2 << 30,
                    "Qwen4 vision planes exceed transfer plan"
                );
                Some(plan::Images::new(
                    widened,
                    context.effective_tokens as usize,
                    page,
                ))
            } else {
                None
            },
            table: &table,
            cache: &cache,
            placement,
            context: context.effective_tokens as usize,
            slots: requested_slots(config),
            kv_limit: config.kv_cache_budget_bytes.filter(|n| *n != 0),
            spill: config
                .slot_spill_budget_bytes
                .unwrap_or(operator_settings::DEFAULT_SLOT_SPILL_BUDGET_BYTES),
            lcp: config.lcp_resume_budget.bytes(),
        },
    };
    let device = MlxDevice::new()?;
    let (report, reservation) =
        candidate.reserve(resident_memory::process(), path, pool, || {
            ple::Capacity::read(Some(&device))
        })?;
    Ok((report, reservation, set))
}

pub(super) fn withhold(path: &Path, config: &EngineConfig, pool: Option<u64>) -> anyhow::Error {
    evaluate(path, config, pool, false)
        .unwrap_or_else(Report::rejected)
        .into()
}

fn resolve(
    args: &cli::ServePlanningArgs,
    defaults: Option<&ServeDefaultsV2>,
    lcp: Option<&str>,
) -> Result<EngineConfig> {
    let settings =
        operator_settings::resolve_kv_persist_budget(args.kv_persist_budget.as_deref(), defaults)
            .map_err(anyhow::Error::msg)?;
    operator_settings::validate_kv_persist_plan(args.kv_persist_path.as_deref(), settings)
        .map_err(anyhow::Error::msg)?;
    Ok(EngineConfig {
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
        slot_spill_budget_bytes: Some(
            operator_settings::resolve_slot_spill_budget(
                args.slot_spill_budget.as_deref(),
                defaults,
            )
            .map_err(anyhow::Error::msg)?
            .bytes,
        ),
        kv_persist_dir: args.kv_persist_path.clone(),
        kv_persist_budget_bytes: settings.bytes.unwrap_or_default(),
        ..EngineConfig::default()
    })
}

pub(super) fn info(args: &cli::InfoArgs, defaults: Option<&ServeDefaultsV2>) -> Result<()> {
    let result = (|| {
        ensure!(
            args.mmproj.is_none(),
            "Qwen4 C2 owns its paired projector; omit --mmproj"
        );
        let config = resolve(&args.planning, defaults, args.lcp_resume_budget.as_deref())?;
        evaluate(
            &args.model,
            &config,
            None,
            args.planning.experimental_qwen4_images,
        )
    })();
    result.unwrap_or_else(Report::rejected).print()
}

/// Native weights are mapped on the owning thread after a fresh L2 decision.
/// Only the admission owner constructs these budgets.
pub(super) struct Runtime {
    pub archive: Option<cache::Archive>,
    pub projector: [u8; 32],
    pub images: Option<Pair>,
    pub source: crate::inference::models::qwen4exp::forward::Source,
    pub context: usize,
    pub slots: usize,
    pub ple: ple::Charge,
    pub weights: usize,
    pub committed: usize,
    pub pending: usize,
    /// Per live mark; admission reserves their combined size per slot.
    pub anchor: usize,
    pub peak: u64,
    pub reservation: Arc<Reservation>,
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
    path: &Path,
    config: &EngineConfig,
    expected: [u8; 32],
    pool: u64,
    images: bool,
) -> Result<Runtime> {
    let (report, reservation, set) = admit(path, config, Some(pool), images)?;
    ensure!(
        set.identity() == expected,
        "Qwen4 catalog generation changed; restart and re-admit"
    );
    let mut runtime = runtime(report, reservation, set)?;
    if let Some(root) = &config.kv_persist_dir {
        let directory = crate::core::bounded_file::StableDirectory::create_and_open(root)?;
        let key = archive_key(directory.canonical_path())?;
        let budget = match config.kv_persist_budget_bytes {
            0 => u64::MAX,
            n => n,
        };
        runtime.archive = Some(cache::Archive::open(
            directory.canonical_path(),
            budget,
            key,
        )?);
    }
    Ok(runtime)
}

fn runtime(report: Report, reservation: Reservation, set: Arc<VerifiedSet>) -> Result<Runtime> {
    let decision = report.decision.context("missing Qwen4 admission")?;
    ensure!(
        decision.profile == "qwen4exp-bf16",
        "expected official paired Qwen4 BF16"
    );
    let terms = decision.bytes;
    let slot = terms.per_slot;
    Ok(Runtime {
        archive: None,
        projector: hex::FromHex::from_hex(&decision.projector_sha256)
            .context("malformed Qwen4 projector digest")?,
        images: terms
            .images
            .map(|_| Pair::from_verified(Arc::clone(&set), VisionProfile::Official))
            .transpose()?,
        source: crate::inference::models::qwen4exp::forward::Source::from_verified(set)?,
        context: decision.context_per_slot,
        slots: decision.slots as usize,
        ple: terms.ple,
        weights: (terms.weights.body
            + terms.weights.shared_embedding_and_head
            + terms.weights.prepared_planes) as usize,
        committed: slot.committed as usize,
        pending: (slot.pending_except_ple + slot.pending_ple) as usize,
        anchor: slot.anchor as usize / plan::mark_count(decision.context_per_slot),
        peak: terms.peak,
        reservation: Arc::new(reservation),
    })
}
