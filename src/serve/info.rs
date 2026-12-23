//! Static serving preflight for `hf2q info`.
//!
//! Model and projector compatibility is derived from GGUF metadata and tensor
//! directories without decoding tensors or initializing Metal. When the text
//! GGUF declares an exact projector digest, the requested projector is
//! additionally streamed as bytes to verify that checksum.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mlx_native::gguf::GgufFile;

use crate::cli;
use crate::core::provenance::Provenance;
use crate::inference::models::deepseek4::Deepseek4Model;
use crate::inference::models::qwen35::model::Qwen35Model;
use crate::inference::vision::mmproj::{self, ArchProfile, MmprojConfig};
use crate::setup::ServeDefaultsV2;

use super::api::engine::{EngineMode, VisionConsumerContract};
use super::config::Gemma4Config;
use super::info_catalog::{
    validate_family_context_floor, validate_gemma_tensors, validate_qwen35_tensors,
    validate_tensor_headers,
};
use super::operator_settings::{
    self, EffectiveServeBehavior, ResolvedContext, ResolvedKvBudget, ResolvedSchedulerOrigins,
};

pub(super) struct StaticInspection {
    pub(super) model_path: PathBuf,
    pub(super) model_id: String,
    pub(super) architecture: String,
    pub(super) family: &'static str,
    pub(super) quant: String,
    pub(super) file_bytes: u64,
    pub(super) body_bytes: u64,
    pub(super) engram_bytes: u64,
    pub(super) storage_ranges: Vec<String>,
    pub(super) storage_page_size: usize,
    /// Shared named-term pre-mapping report; no Metal device is initialized.
    pub(super) resource_report: Option<String>,
    pub(super) metadata_count: usize,
    pub(super) tensor_count: usize,
    pub(super) context: ResolvedContext,
    pub(super) engine_mode: EngineMode,
    /// ADR-062 D1 — provenance of the effective scheduler and slot count.
    pub(super) scheduler_origins: ResolvedSchedulerOrigins,
    /// ADR-062 D1 — the effective sampling defaults with the origin of
    /// each value.
    pub(super) behavior: EffectiveServeBehavior,
    pub(super) kv_budget: ResolvedKvBudget,
    pub(super) kv_persist_dir: Option<PathBuf>,
    pub(super) kv_persist_budget: ResolvedKvBudget,
    pub(super) kv_bytes_per_token: u64,
    pub(super) kv_fixed_bytes_per_slot: u64,
    pub(super) vision: String,
    pub(super) projector: Option<PathBuf>,
    pub(super) glp: Option<String>,
    pub(super) graft: Option<String>,
    pub(super) support: Result<&'static str>,
}

pub fn cmd_info(
    mut args: cli::InfoArgs,
    operator_defaults: Option<&ServeDefaultsV2>,
    report_rejection: bool,
) -> Result<()> {
    args.validate_experimental_modifiers()?;
    if args.planning.experimental_qwen4_ple.is_some() {
        return super::qwen4_admission::info(&args, operator_defaults);
    }
    let requested_model = args.model.clone();
    let inspected = (|| {
        let snapshot = crate::core::split_artifact::resolve_split_bundle(&requested_model)?;
        if let Some(snapshot) = snapshot.as_ref() {
            // DeepSeek-V4.1 judges a projector by its own tensors.
            if let Some(explicit) = args.mmproj.as_deref()
                .filter(|_| snapshot.manifest().text.architecture != "deepseek41")
            {
                let selected = std::fs::canonicalize(explicit)?;
                anyhow::ensure!(
                    snapshot.projector_path().map(std::fs::canonicalize).transpose()?.as_deref()
                        == Some(selected.as_path()),
                    "explicit projector differs from the selected immutable split generation",
                );
            }
            if let Some(explicit) = args.dspark.as_deref() {
                use crate::core::split_artifact::SplitCompanionRole;
                if let Some(drafter) = snapshot.manifest().companions.iter()
                    .find(|entry| entry.role == SplitCompanionRole::DsparkDrafter)
                {
                    let member = snapshot.generation_dir().join(&drafter.file.name);
                    anyhow::ensure!(
                        std::fs::canonicalize(explicit)? == std::fs::canonicalize(member)?,
                        "explicit DSpark differs from the selected immutable split generation"
                    );
                }
            }
            args.model = snapshot.first_shard_path().to_owned();
            // The 1017 preflight checks the immutable generation's companions
            // as data. Their presence must not request vision execution.
            if snapshot.manifest().text.architecture != "deepseek41" {
                args.mmproj = snapshot.projector_path().map(Path::to_owned);
            }
        }
        let report = inspect(&args, operator_defaults)?;
        if let Some(snapshot) = snapshot.as_ref() {
            anyhow::ensure!(
                snapshot.manifest().text.architecture == report.architecture,
                "split document architecture differs from the text GGUF"
            );
            println!("Split document: {}", requested_model.display());
            println!("Split authority: unverified-local membership; payloads not authenticated");
        }
        if let Some(path) = &args.dspark {
            println!(
                "DSpark: {} (path assertion for inspection only; does not enable drafting)",
                path.display()
            );
        }
        Ok::<_, anyhow::Error>(report)
    })();
    match inspected {
        Ok(report) => {
            super::info_report::print_report(&report);
            report.support.map(|_| ())
        }
        Err(error) => {
            if report_rejection {
                print_early_rejection(&requested_model, &format!("{error:#}"));
            }
            Err(error)
        }
    }
}

/// Preserve `info`'s final-line/exit-status contract for failures that occur
/// before GGUF inspection begins, including an invalid selected setup file.
pub(crate) fn print_early_rejection(model: &Path, reason: &str) {
    let reason = reason
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");
    let reason = if reason.is_empty() {
        "unknown static preflight failure"
    } else {
        &reason
    };
    println!("Model: {}", model.display());
    println!(
        "Validation: static preflight (tensor payloads not decoded or uploaded; Metal not initialized)"
    );
    println!("Serve support: rejected — {reason}");
}

fn inspect(
    args: &cli::InfoArgs,
    operator_defaults: Option<&ServeDefaultsV2>,
) -> Result<StaticInspection> {
    anyhow::ensure!(
        args.model.is_file(),
        "model GGUF not found: {}",
        args.model.display()
    );
    let mut gguf = crate::inference::gguf_storage::open(&args.model)
        .map_err(|error| anyhow::anyhow!("GGUF header parse failed: {error:#}"))?;
    let architecture = gguf
        .metadata_string("general.architecture")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| anyhow::anyhow!("GGUF is missing required `general.architecture`"))?
        .to_owned();
    if architecture == crate::arch::entries::inkling2_loop::ENTRY.arch {
        anyhow::bail!(crate::arch::entries::inkling2_loop::refusal("serving"));
    }
    let pair_guard = args
        .mmproj
        .as_deref()
        // The family preflight below retains and verifies its own projector.
        .filter(|_| architecture != "deepseek41")
        .map(|projector| {
            crate::core::paired_artifact::PairReadGuard::acquire_read_only(&args.model, projector)
                .map_err(|error| anyhow::anyhow!(error))
        })
        .transpose()?;
    if pair_guard.is_some() {
        // Judge the generation the lock protects, not the one it replaced.
        gguf = crate::inference::gguf_storage::open(&args.model)
            .map_err(|error| anyhow::anyhow!("GGUF header parse failed: {error:#}"))?;
    }
    if !matches!(
        architecture.as_str(),
        "gemma4" | "qwen35" | "qwen35moe" | "deepseek4" | "deepseek41" | "qwen3_vl" | "qwen3vl" | "qwen3vlmoe"
    ) {
        anyhow::bail!(
            "unsupported GGUF general.architecture={architecture:?}; supported serve runtimes are gemma4, qwen35, qwen35moe, deepseek4, and profile-qualified deepseek41"
        );
    }
    if let Some(path) = &args.kv_graft {
        anyhow::ensure!(
            architecture == "deepseek41",
            "capability_unsupported: --kv-graft inspection requires a deepseek41 target"
        );
        anyhow::ensure!(
            path != Path::new("auto") && path.is_file(),
            "--kv-graft inspection requires an explicit local GGUF file"
        );
    }
    if args.glp.is_some() {
        anyhow::ensure!(
            architecture == "deepseek41",
            "capability_unsupported: --glp inspection requires a deepseek41 target"
        );
        // Resolution below shares serve's auto/explicit reference rules,
        // after the selected generation has passed source admission.
    }
    if let Some(path) = &args.dspark {
        use crate::inference::models::deepseek4::dspark;
        anyhow::ensure!(
            architecture == "deepseek41",
            "capability_unsupported: --dspark inspection requires a deepseek41 target"
        );
        anyhow::ensure!(path.is_file(), "DSpark GGUF not found: {}", path.display());
        let drafter = dspark::open_header(path, dspark::ArtifactRole::Drafter)
            .with_context(|| format!("open DSpark GGUF {}", path.display()))?;
        // Both validators bind the token map and geometry to the same fixed
        // 1017 contract. Neither constructs a device or maps a tensor.
        dspark::inspect_drafter(&drafter)?;
        dspark::inspect_target(&gguf)?;
    }
    let requested = operator_settings::requested_context(args.planning.ctx, operator_defaults)
        .map_err(anyhow::Error::msg)?;
    let mut context = operator_settings::resolve_context_for_gguf(&gguf, requested)
        .map_err(anyhow::Error::msg)?;
    validate_family_context_floor(&gguf, context).map_err(anyhow::Error::msg)?;
    let mut engine_mode = operator_settings::resolve_scheduler(&args.planning, operator_defaults)
        .map_err(anyhow::Error::msg)?;
    if gguf.metadata_string("general.architecture") == Some("deepseek41") {
        engine_mode = super::deepseek41_mode(engine_mode);
    }
    // ADR-062 D1 — report the effective scheduler/slot values and sampling
    // defaults with the origin of each value. `info` has no behavior flags,
    // so this previews the matching bare serve; its CLI `--default-*`
    // flags override at serve time.
    let scheduler_origins =
        operator_settings::resolve_scheduler_origins(&args.planning, operator_defaults);
    let cli_behavior = operator_settings::resolve_serve_behavior(&cli::ServeBehaviorArgs {
        default_repetition_penalty: None,
        default_thinking_token_budget: None,
        default_tool_thinking_token_budget: None,
    })
    .map_err(anyhow::Error::msg)?;
    let kv_budget = operator_settings::resolve_kv_cache_budget(
        args.planning.kv_cache_budget.as_deref(),
        operator_defaults,
    )
    .map_err(anyhow::Error::msg)?;
    let kv_persist_budget = operator_settings::resolve_kv_persist_budget(
        args.planning.kv_persist_budget.as_deref(),
        operator_defaults,
    )
    .map_err(anyhow::Error::msg)?;
    operator_settings::validate_kv_persist_plan(
        args.planning.kv_persist_path.as_deref(),
        kv_persist_budget,
    )
    .map_err(anyhow::Error::msg)?;
    // #727: reject an invalid spill budget exactly as serve would. The budget
    // only bounds host memory used after slot reclaims, so the static
    // capacity preview below does not include it.
    operator_settings::resolve_slot_spill_budget(
        args.planning.slot_spill_budget.as_deref(),
        operator_defaults,
    )
    .map_err(anyhow::Error::msg)?;

    validate_tensor_headers(&gguf)?;
    let storage = crate::inference::gguf_storage::plan(&gguf)?;
    let file_bytes = crate::inference::gguf_storage::file_bytes(&gguf)?;
    let body_bytes = u64::try_from(storage.storage_plan().physical_byte_len())?;
    let engram_bytes = u64::try_from(storage.storage_plan().excluded_byte_len())?;
    let storage_page_size = storage.assumed_page_size();
    let mut storage_ranges = Vec::new();
    for index in 0..gguf.shard_count() {
        let shard = gguf.shard_info(index).expect("native shard index");
        storage_ranges.push(if shard.tensor_data_offset >= shard.file_len {
            format!("Shard {}: {} ({} bytes; tensor data empty)",
                index + 1, shard.path.as_deref().unwrap_or(&args.model).display(), shard.file_len)
        } else {
            format!(
                "Shard {}: {} ({} bytes; tensor data [{}, {}))",
                index + 1, shard.path.as_deref().unwrap_or(&args.model).display(),
                shard.file_len, shard.tensor_data_offset, shard.file_len
            )
        });
        for segment in storage.segments().iter().filter(|segment| segment.shard_index() == index) {
            storage_ranges.push(format!(
                "  Body range [{}, {}); registered pages [{}, {}) ({} bytes)",
                segment.file_start(), segment.file_end(),
                segment.registered_file_start(), segment.registered_file_end(),
                segment.root_byte_len()
            ));
        }
        for tensor in storage.excluded_tensors().iter().filter(|tensor| tensor.shard_index() == index) {
            storage_ranges.push(format!(
                "  Engram range [{}, {}) ({} bytes; excluded from Metal)",
                tensor.file_start(), tensor.file_end(), tensor.logical_bytes()
            ));
        }
    }

    let mut v41 = (architecture == "deepseek41").then(|| {
        super::api::engine_deepseek41::preflight(
            &gguf,
            &args.model,
            context.effective_tokens,
            args.mmproj.as_deref(),
        )
        .and_then(|prepared| {
            prepared.with_graft(args.kv_graft.as_deref(), &gguf).map_err(|error| {
                anyhow::anyhow!("KV graft inspection failed: {}", format!("{error:#}").escape_debug())
            })
        })
        .and_then(|prepared| {
            let glp = args
                .glp
                .as_deref()
                .map(|reference| {
                    let path = crate::inference::glp::resolve_glp_for_load(
                        reference, &args.model, &architecture,
                    )?;
                    crate::inference::glp::flash1017::read_policy(
                        &path, args.glp_alpha, &gguf,
                    )
                })
                .transpose()
                .map_err(|error| {
                    // The launcher reads one verdict line. Keep the binding
                    // failure actionable without emitting metadata controls.
                    anyhow::anyhow!("GLP inspection failed: {}", format!("{error:#}").escape_debug())
                })?;
            Ok((prepared, glp))
        })
    });
    let mut v41_admission = None;
    let mut v41_vision = None;
    let mut glp = None;
    let mut graft = None;
    let resource_report = if matches!(architecture.as_str(), "deepseek4" | "deepseek41") {
        use crate::inference::models::deepseek4::resource_admission::CapacitySnapshot;
        let report = (|| -> Result<String> {
            let capacity = CapacitySnapshot::for_info();
            let mut plan = super::load_resource_admission::plan(
                &gguf, context.effective_tokens, engine_mode,
                super::load_resource_admission::AllocationProfile {
                    persistence: args.planning.kv_persist_path.is_some(),
                    ..Default::default()
                },
                capacity.physical_memory_bytes()?,
            )?;
            let mut lowered = None;
            if let Some(Ok((prepared, glp))) = &mut v41 {
                let want = super::api::engine_deepseek41::Request {
                    slots: plan.envelope.slots,
                    slots_set: !operator_settings::slots_by_default(&args.planning, operator_defaults),
                    context_set: requested.is_some(),
                    persistent: args.planning.kv_persist_path.is_some(),
                    kv_budget: kv_budget.bytes,
                };
                let fit = prepared.fit(&gguf, glp.as_ref(), &want, |plan| {
                    anyhow::ensure!(!plan.assess(&capacity)?.violates_physical, "too little memory");
                    Ok(())
                })?;
                plan = fit.plan;
                lowered = fit.lowered;
                context.effective_tokens = prepared.context;
                if let super::api::engine::EngineMode::SlotAware { max_slots } = &mut engine_mode {
                    *max_slots = plan.envelope.slots;
                }
                v41_vision = prepared.vision_summary(plan.envelope.slots);
            }
            let mut text = plan.report(&capacity, kv_budget.bytes)?;
            if let Some(Ok((prepared, _))) = &v41 {
                use std::fmt::Write;
                writeln!(text, "DeepSeek routes: {}", prepared.route_summary())?;
                if let Some(lowered) = lowered {
                    writeln!(text, "Memory: {lowered}")?;
                }
            }
            if architecture == "deepseek41" {
                // `for_info` deliberately has no Metal sample. Reject a known
                // host deficit now; device headroom is checked before mapping.
                v41_admission = Some((
                    plan.planned_kv_bytes,
                    plan.assess(&capacity)?.violates_physical,
                ));
            }
            Ok(text)
        })();
        Some(report.unwrap_or_else(|error| format!("Resource admission: unavailable — {error:#}\n")))
    } else {
        None
    };

    let mut support = Ok("ready");
    let (family, kv_bytes_per_token, kv_fixed_bytes_per_slot, vision_contract) = match architecture
        .as_str()
    {
        "gemma4" => {
            let cfg = Gemma4Config::from_gguf(&gguf)
                .context("Gemma 4 metadata/config validation failed")?;
            validate_gemma_tensors(&gguf, &cfg)?;
            crate::inference::models::gemma4::tokenizer::build_tokenizer_from_gguf(&gguf)
                .context("Gemma 4 embedded tokenizer validation failed")?;
            let template = gguf
                .metadata_string("tokenizer.chat_template")
                .unwrap_or(crate::serve::FALLBACK_GEMMA4_API_CHAT_TEMPLATE);
            crate::core::chat_templates::validate_tool_chat_template("gemma4", template).map_err(
                |error| anyhow::anyhow!("Gemma 4 chat-template validation failed: {error}"),
            )?;
            let contract = vision_contract(
                &gguf,
                ArchProfile::Gemma4Siglip,
                cfg.hidden_size as u32,
                Some(0),
            )?;
            (
                "Gemma 4",
                super::load_info::gemma4_slot_kv_bytes_per_token(&cfg),
                super::load_info::gemma4_fixed_kv_bytes_per_slot(&cfg),
                Some(contract),
            )
        }
        "qwen35" | "qwen35moe" => {
            let cfg = Qwen35Model::load_config_only(&gguf)
                .context("Qwen3.5/3.6 metadata/config validation failed")?;
            validate_qwen35_tensors(&gguf, &cfg)?;
            let tokenizer =
                crate::inference::models::qwen35::tokenizer::build_tokenizer_from_gguf(&gguf)
                    .context("Qwen embedded tokenizer validation failed")?;
            let template = gguf
                .metadata_string("tokenizer.chat_template")
                .unwrap_or(crate::core::chat_templates::QWEN3_CHATML);
            crate::core::chat_templates::validate_tool_chat_template(&architecture, template)
                .map_err(|error| {
                    anyhow::anyhow!("Qwen chat-template validation failed: {error}")
                })?;
            let has_vision_markers = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
                .iter()
                .all(|token| tokenizer.token_to_id(token).is_some());
            let vision_contract = (gguf.metadata_string("hf2q.vision.projector_profile")
                == Some("qwen3vl_siglip")
                || has_vision_markers)
                .then(|| {
                    vision_contract(
                        &gguf,
                        ArchProfile::Qwen3VlSiglip,
                        cfg.hidden_size,
                        gguf.metadata_u32("hf2q.vision.deepstack_output_count"),
                    )
                })
                .transpose()?;
            let tq_active = super::api::tq_packed_descriptor::is_tq_active_mode();
            (
                "Qwen 3.5/3.6/3.8",
                super::load_info::qwen35_slot_kv_bytes_per_token(&cfg, tq_active),
                super::load_info::qwen35_fixed_kv_bytes_per_slot(&cfg),
                vision_contract,
            )
        }
        "deepseek4" => {
            let cfg = Deepseek4Model::load_config_only(&gguf)
                .context("DeepSeek-V4 metadata/config validation failed")?;
            crate::inference::models::deepseek4::weights::validate_tensor_catalog(&gguf, &cfg)
                .map_err(|error| anyhow::anyhow!("DeepSeek-V4 tensor catalog: {error}"))?;
            crate::inference::models::deepseek4::tokenizer::build_tokenizer_from_gguf(&gguf)
                .context("DeepSeek-V4 embedded tokenizer validation failed")?;
            (
                "DeepSeek V4 Flash",
                6_880,
                super::load_info::deepseek4_fixed_kv_bytes_per_slot(&cfg, 6_880),
                None,
            )
        }
        "deepseek41" => {
            support = (|| -> Result<&'static str> {
                let (prepared, policy) = v41.context("missing deepseek41 preflight")??;
                if let Some(bank) = &prepared.graft {
                    graft = Some(format!(
                        "owners=4 rows={} context={} shared_bytes={} sha256={} (inspection only)",
                        bank.rows(), prepared.context, bank.bytes(), hex::encode(bank.digest())
                    ));
                }
                if let Some(policy) = policy {
                    // JSON escapes metadata controls: launcher verdicts stay
                    // one line, and inspection does not authorize execution.
                    glp = Some(format!(
                        "{} cache_identity={} (inspection only)",
                        policy.report(),
                        hex::encode(policy.cache_identity()),
                    ));
                }
                if let Some(path) = &args.dspark {
                    prepared.check_draft_path(path)?;
                }
                let slots = super::deepseek41_slots(engine_mode);
                let (kv_bytes, insufficient) = v41_admission
                    .context("resource_admission_failed: deepseek41 host plan unavailable")?;
                anyhow::ensure!(
                    !insufficient,
                    "resource_admission_failed: physical memory minus OS reserve is insufficient"
                );
                let per_slot = prepared.cache_bytes;
                let total = per_slot
                    .checked_mul(u64::from(slots))
                    .context("resource_admission_failed: deepseek41 aggregate KV size overflow")?;
                anyhow::ensure!(
                    kv_bytes == total,
                    "resource_admission_failed: planned KV {kv_bytes} differs from the 1017 cache layout ({slots} slots at {per_slot} bytes each)"
                );
                if let Some(budget) = kv_budget.bytes {
                    anyhow::ensure!(
                        budget >= kv_bytes,
                        "resource_admission_failed: --kv-cache-budget {budget} is below the deepseek41 requirement of {kv_bytes} bytes ({slots} slots at {per_slot} bytes each)"
                    );
                }
                if v41_vision.is_some() {
                    Ok("ready (text + vision; Metal admission pending)")
                } else {
                    Ok("ready (text-only; Metal admission pending)")
                }
            })();
            // The exact shared-source plan owns sizing, including the partial
            // ratio-two group at odd contexts. There is no linear estimate.
            ("DeepSeek V4.1 Flash", 0, 0, None)
        }
        "qwen3_vl" | "qwen3vl" => {
            support = Err(anyhow::anyhow!(
                    "Qwen3-VL architecture {architecture:?} is recognized, but the serve engine seam is not wired (ADR-041 iter-9b); serving would reject this model before tensor loading"
                ));
            ("Qwen 3 VL", 0, 0, None)
        }
        "qwen3_vl_moe" | "qwen3vlmoe" => {
            support = Err(anyhow::anyhow!(
                    "Qwen3-VL MoE architecture {architecture:?} is recognized, but no supported hf2q serve pipeline can consume it"
                ));
            ("Qwen 3 VL MoE", 0, 0, None)
        }
        other => {
            support = Err(anyhow::anyhow!(
                "unsupported GGUF general.architecture={other:?}; supported serve runtimes are gemma4, qwen35, qwen35moe, deepseek4, and profile-qualified deepseek41"
            ));
            ("Unsupported", 0, 0, None)
        }
    };

    // Flash-1017 has a generation-bound encoder, not a generic mmproj
    // contract. Its family preflight owns the admission verdict.
    let projector = if architecture == "deepseek41" {
        None
    } else if let Some(path) = args.mmproj.as_deref() {
        if support.is_ok() {
            validate_projector(
                &gguf,
                path,
                vision_contract.clone(),
                pair_guard
                    .as_ref()
                    .expect("pair guard acquired whenever --mmproj is present"),
            )?;
        }
        Some(path.to_path_buf())
    } else {
        None
    };
    let vision = if architecture == "deepseek41" {
        v41_vision.unwrap_or_else(|| "off; name a projector file with --mmproj to answer image questions".to_owned())
    } else {
        match (vision_contract.is_some(), projector.is_some()) {
            (true, true) => "supported; explicit compatible projector supplied".to_owned(),
            (true, false) => "supported by text model; image input requires --mmproj".to_owned(),
            (false, true) => "projector supplied but text model has no vision contract".to_owned(),
            (false, false) => "not supported by this text model".to_owned(),
        }
    };
    if support.is_ok() && projector.is_some() && vision_contract.is_none() {
        support = Err(anyhow::anyhow!(
            "capability_unsupported: the text artifact has no exact vision-consumer contract"
        ));
    }

    let model_id = gguf
        .metadata_string("general.name")
        // DeepSeek's accepted artifact stores the source digest as its
        // general.name. Mirror the serving loader: prefer that metadata only
        // when it is descriptive, otherwise expose the stable file stem.
        .filter(|name| {
            !matches!(architecture.as_str(), "deepseek4" | "deepseek41")
                || name.to_ascii_lowercase().contains("deepseek")
        })
        .map(|name| crate::inference::gguf_storage::model_name(name).to_owned())
        .or_else(|| crate::inference::gguf_storage::path_model_id(&args.model))
        .unwrap_or_else(|| "unknown".to_owned());
    let quant =
        super::load_info::infer_quant_label(&gguf).unwrap_or_else(|| "unknown/mixed".to_owned());
    // ADR-062 D1 — `family_serve_profile` is the value authority, resolved
    // from the same GGUF-architecture registration the serving engine uses,
    // so the preview below is the bare-serve effective behavior.
    let behavior = operator_settings::resolve_effective_serve_behavior(
        &cli_behavior,
        super::api::registry::find_for_architecture(&architecture)
            .map(|registration| registration.family),
    );
    Ok(StaticInspection {
        model_path: args.model.clone(),
        model_id,
        architecture,
        family,
        quant,
        file_bytes,
        body_bytes,
        engram_bytes,
        storage_ranges,
        storage_page_size,
        resource_report,
        metadata_count: gguf.metadata_count(),
        tensor_count: gguf.tensor_count(),
        context,
        engine_mode,
        scheduler_origins,
        behavior,
        kv_budget,
        kv_persist_dir: args.planning.kv_persist_path.clone(),
        kv_persist_budget,
        kv_bytes_per_token,
        kv_fixed_bytes_per_slot,
        vision,
        projector,
        glp,
        graft,
        support,
    })
}

fn vision_contract(
    gguf: &GgufFile,
    profile: ArchProfile,
    output_width: u32,
    deepstack_output_count: Option<u32>,
) -> Result<VisionConsumerContract> {
    let source_sha256 = match crate::core::provenance::detect(gguf) {
        Provenance::Hf2q { source_sha256, .. } => Some(source_sha256),
        Provenance::External => None,
    };
    let expected_projector_sha256 =
        crate::core::provenance::projector_sha256(gguf).map_err(anyhow::Error::msg)?;
    Ok(VisionConsumerContract {
        profile,
        output_width,
        deepstack_output_count,
        source_sha256,
        expected_projector_sha256,
    })
}

fn validate_projector(
    text_gguf: &GgufFile,
    path: &Path,
    contract: Option<VisionConsumerContract>,
    pair_guard: &crate::core::paired_artifact::PairReadGuard,
) -> Result<()> {
    anyhow::ensure!(path.is_file(), "mmproj GGUF not found: {}", path.display());
    let gguf = crate::inference::gguf_storage::open(path)
        .map_err(|error| anyhow::anyhow!("mmproj GGUF header parse failed: {error}"))?;
    validate_tensor_headers(&gguf).context("mmproj tensor directory validation failed")?;
    crate::core::provenance::artifact_identity::validate_pair_authority(text_gguf, &gguf)?;
    let cfg = MmprojConfig::from_gguf(&gguf).context("mmproj config validation failed")?;
    let names = gguf.tensor_names();
    mmproj::validate_tensor_set(&cfg, &names).context("mmproj tensor-set validation failed")?;
    let profile = mmproj::detect_arch_profile_with_projector(&cfg.projector, &names);
    anyhow::ensure!(
        profile.is_supported(),
        "mmproj architecture profile {:?} has no hf2q runtime",
        profile
    );
    let source_sha256 = match crate::core::provenance::detect(&gguf) {
        Provenance::Hf2q { source_sha256, .. } => Some(source_sha256),
        Provenance::External => None,
    };
    let expected_hash = contract
        .as_ref()
        .and_then(|contract| contract.expected_projector_sha256.as_deref());
    let artifact_hash = expected_hash
        .map(|_| {
            crate::core::sha256::compute_file_sha256(path)
                .with_context(|| format!("hash bound projector {}", path.display()))
        })
        .transpose()?;
    pair_guard
        .validate_static(text_gguf, &gguf, artifact_hash.as_deref())
        .map_err(|error| anyhow::anyhow!(error))?;
    super::validate_mmproj_text_binding(
        contract,
        profile,
        cfg.projection_dim,
        cfg.deepstack_indexes.as_ref().map_or(0, Vec::len),
        source_sha256.as_deref(),
        artifact_hash.as_deref(),
    )
}

#[cfg(test)]
#[path = "info_tests.rs"]
mod tests;
