use super::*;
use crate::{
    core::qwen4_encoding::Qwen4Tokenizer,
    model_spec::{self, ModelSpec, RepositoryModelSpec},
    serve::api::{local_artifacts, qwen4, AppState, ServerConfig},
};
use std::{net::TcpListener, path::PathBuf};

const PROFILE: &str = "qwen4exp-bf16";

fn acknowledge() -> Result<()> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "Qwen4 execution requires HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    for name in [
        "HF2Q_QWEN_SPECULATION",
        "HF2Q_QWEN_SPECULATION_ROUTE",
        "HF2Q_QWEN_JOINT_MTP",
        "HF2Q_QWEN_JOINT_MMA",
    ] {
        if let Some(value) = std::env::var_os(name) {
            ensure!(
                value == "off" || value == "0",
                "{name} is unsupported on Qwen4; disable speculation explicitly"
            );
        }
    }
    Ok(())
}

fn catalog(
    args: &cli::ServeArgs,
    repo: Option<&RepositoryModelSpec>,
    config: &EngineConfig,
) -> Result<Vec<(String, PathBuf)>> {
    let mut entries = std::collections::BTreeMap::new();
    let mut insert = |path: PathBuf| -> Result<()> {
        let id = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|name| name.strip_suffix(".hf2q.json"))
            .filter(|s| !s.is_empty() && !s.contains(char::is_control))
            .context("Qwen4 expects a named .hf2q.json descriptor")?
            .to_owned();
        if let Some(old) = entries.insert(id.clone(), path.clone()) {
            ensure!(old == path, "ambiguous Qwen4 catalog name: {id}");
        }
        Ok(())
    };
    if let Some(path) = &args.model {
        insert(path.clone())?;
    }
    for root in &args.model_dirs {
        ensure!(root.is_dir(), "Qwen4 --model-dir is not a directory");
        for (path, bundle) in local_artifacts::split_directory_artifacts(root).bundles {
            if bundle.manifest().profile == PROFILE {
                insert(path)?;
            }
        }
    }
    if let Some(repo) = repo {
        let path = super::hub::resolve(
            repo,
            args.output.as_deref(),
            config,
            args.experimental_qwen4_preflight,
            args.planning.experimental_qwen4_images,
        )?;
        entries.insert(repo.repository.clone(), path);
    }
    ensure!(
        !entries.is_empty(),
        "no paired Qwen4 BF16 candidate; supply MODEL or --model-dir"
    );
    Ok(entries.into_iter().collect())
}

pub(in crate::serve) fn serve(
    args: &cli::ServeArgs,
    server: ServerConfig,
    defaults: Option<&ServeDefaultsV2>,
    repo: Option<&RepositoryModelSpec>,
) -> Result<()> {
    let result = (|| -> Result<_> {
        acknowledge()?;
        ensure!(
            args.chat_owned_listener_fd.is_none(),
            "chat-owned listener descriptors are not supported on the experimental Qwen4 endpoint"
        );
        ensure!(
            args.mmproj.is_none() && args.embedding_model.is_none() && !args.no_integrity,
            "Qwen4 requires verified paired artifacts; omit --mmproj, --embedding-model and --no-integrity"
        );
        ensure!(
            matches!(args.overflow_policy, cli::OverflowPolicyArg::Reject),
            "Qwen4 only supports --overflow-policy reject"
        );
        ensure!(
            args.operator_ui != cli::OperatorUiArg::Dashboard,
            "Qwen4 does not support --operator-ui dashboard"
        );
        ensure!(
            (1..=32).contains(&args.queue_capacity),
            "Qwen4 --queue-capacity must be 1..=32"
        );
        ensure!(server.port > 0, "Qwen4 requires a nonzero port");
        let mut config = resolve(&args.planning, defaults, args.lcp_resume_budget.as_deref())?;
        config.config_path.clone_from(&args.config);
        config.tokenizer_path.clone_from(&args.tokenizer);
        config.dwq_overlay_path.clone_from(&args.dwq_overlay);
        config.kv_graft_path.clone_from(&args.kv_graft);
        config.glp_reference.clone_from(&args.glp);
        config.glp_alpha = args.glp_alpha;
        config.queue_capacity = args.queue_capacity;
        validate_options(&config)?;
        if let EngineMode::SlotAware { max_slots } = config.engine_mode {
            ensure!(
                (1..=4).contains(&max_slots),
                "Qwen4 requires --max-slots 1..=4"
            );
        }
        // Keep the actual bound socket through activation, not a check then
        // a second bind. Nothing is resolved or transferred on a port conflict.
        let listener = TcpListener::bind((server.host.as_str(), server.port))
            .with_context(|| format!("bind Qwen4 {}:{}", server.host, server.port))?;
        let mut models = Vec::new();
        let mut tokenizer = None;
        let mut receipts = Vec::new();
        for (id, path) in catalog(args, repo, &config)? {
            let images = args.planning.experimental_qwen4_images;
            let (mut report, _reservation, set) = admit(&path, &config, None, images)?;
            let decision = report.decision.as_ref().context("no Qwen4 decision")?;
            ensure!(
                decision.profile == PROFILE,
                "Qwen4 requires the official paired BF16 profile"
            );
            if tokenizer.is_none() {
                // Every B1 publication has the same authenticated E1 ranks.
                tokenizer = Some(Qwen4Tokenizer::from_gguf(set.text())?);
            }
            models.push(qwen4::Model {
                id,
                path,
                identity: set.identity(),
                context: decision.context_per_slot,
                peak: decision.bytes.peak,
                projector: decision.projector_sha256.clone(),
                images,
            });
            report.runtime = if images {
                "experimental; deferred; text and images; speculation off"
            } else {
                "experimental; deferred; text-only; speculation off"
            };
            receipts.push(report);
        }
        for (model, report) in models.iter().zip(receipts) {
            if args.experimental_qwen4_preflight || !args.quiet {
                println!(
                    "{}",
                    serde_json::json!({
                        "schema":"hf2q.qwen4exp.launch.v1", "model":model.id,
                        "identity":hex::encode(model.identity), "admission":report,
                        "address":listener.local_addr()?.to_string(),
                    })
                );
            }
        }
        Ok((
            listener,
            config,
            models,
            tokenizer.context("empty Qwen4 catalog")?,
        ))
    })();
    let (listener, config, models, tokenizer) = match result {
        Ok(launch) => launch,
        Err(error) => return Report::rejected(error).print(),
    };
    if args.experimental_qwen4_preflight {
        return Ok(());
    }
    let state = AppState::new_for_serve(server, false, args.queue_capacity, None)?;
    qwen4::serve(listener, state, config, models, tokenizer)
}

pub(in crate::serve) fn generate(args: cli::GenerateArgs) -> Result<()> {
    acknowledge()?;
    ensure!(
        args.tokenizer.is_none() && args.config.is_none() && args.mmproj.is_none()
            && args.image.is_none() && args.chat_template.is_none() && args.chat_template_file.is_none(),
        "Qwen4 generate does not support --tokenizer, --config, --mmproj, --image or chat template overrides"
    );
    ensure!(
        !args.benchmark && !args.ignore_eos && !args.speculative && args.kv_bits.is_none(),
        "Qwen4 generate does not support --benchmark, --ignore-eos, --speculative or --kv-bits"
    );
    ensure!(
        args.max_tokens > 0
            && args.temperature.is_finite()
            && args.top_p.is_finite()
            && args.min_p.is_finite()
            && args.repetition_penalty.is_finite(),
        "invalid Qwen4 generation parameters"
    );
    let prompt = match (args.prompt, args.prompt_file) {
        (Some(text), None) => text,
        (None, Some(path)) => std::fs::read_to_string(path)?,
        _ => anyhow::bail!("provide --prompt or --prompt-file"),
    };
    let config = EngineConfig {
        experimental_qwen4_ple: args.experimental_qwen4_ple,
        requested_context: operator_settings::requested_context(args.ctx.or(Some(8192)), None)
            .map_err(anyhow::Error::msg)?,
        engine_mode: EngineMode::SerialFifo,
        // One-shot generation owns no spill store or cross-request registry.
        slot_spill_budget_bytes: Some(0),
        lcp_resume_budget: crate::serve::kv_persist::lcp_registry::LcpResumeBudget::from_bytes(0),
        ..Default::default()
    };
    validate_options(&config)?;
    let path = match args
        .model
        .to_str()
        .map(model_spec::parse_model_spec)
        .transpose()?
    {
        Some(ModelSpec::Repository(repo)) => {
            super::hub::resolve(&repo, None, &config, false, false)?
        }
        _ => args.model,
    };
    let (report, reservation, set) = admit(&path, &config, None, false)?;
    let tokenizer = Qwen4Tokenizer::from_gguf(set.text())?;
    let body = serde_json::json!({
        "model":"qwen4exp", "messages":[{"role":"user","content":prompt}],
        "max_tokens":args.max_tokens, "temperature":args.temperature, "top_p":args.top_p,
        "top_k":args.top_k, "min_p":args.min_p, "repetition_penalty":args.repetition_penalty,
        "reasoning_effort":if args.no_thinking { "off" } else { "high" },
    });
    qwen4::generate(
        runtime(report, reservation, set)?,
        tokenizer,
        &serde_json::to_vec(&body)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn only_paired_launches_default_to_reject() -> Result<()> {
        for (extra, reject) in [
            (&[][..], false),
            (&["--experimental-qwen4-ple", "cpu"][..], true),
            (
                &[
                    "--experimental-qwen4-ple",
                    "cpu",
                    "--experimental-qwen4-images",
                ][..],
                true,
            ),
        ] {
            let args = cli::Cli::try_parse_from(
                ["hf2q", "serve", "--model", "native.hf2q.json"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )?;
            let cli::Command::Serve(args) = args.command else {
                unreachable!()
            };
            if reject {
                assert!(matches!(
                    args.overflow_policy,
                    cli::OverflowPolicyArg::Reject
                ));
            } else {
                assert!(matches!(
                    args.overflow_policy,
                    cli::OverflowPolicyArg::Summarize
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn preflight_requires_opt_in_and_does_not_inherit_summarization() -> Result<()> {
        assert!(
            cli::Cli::try_parse_from(["hf2q", "serve", "--experimental-qwen4-preflight"]).is_err()
        );
        assert!(
            cli::Cli::try_parse_from(["hf2q", "serve", "--experimental-qwen4-images"]).is_err()
        );
        let args = cli::Cli::try_parse_from([
            "hf2q",
            "serve",
            "--experimental-qwen4-preflight",
            "--experimental-qwen4-images",
            "--experimental-qwen4-ple",
            "ssd-prefetch",
            "--scheduler",
            "fifo-serial",
            "--model",
            "native.hf2q.json",
        ])?;
        let cli::Command::Serve(args) = args.command else {
            unreachable!()
        };
        assert!(matches!(
            args.overflow_policy,
            cli::OverflowPolicyArg::Reject
        ));
        let models = catalog(&args, None, &EngineConfig::default())?;
        assert_eq!(
            models,
            vec![("native".into(), PathBuf::from("native.hf2q.json"))]
        );
        Ok(())
    }

    #[test]
    fn blocked_routes_refuse_before_hub_resolution() {
        let mut config = EngineConfig::default();
        config.glp_reference = Some("owner/vector".into());
        assert!(validate_options(&config)
            .unwrap_err()
            .to_string()
            .contains("--glp"));
        config.glp_reference = None;
        config.kv_graft_path = Some("graft".into());
        assert!(validate_options(&config)
            .unwrap_err()
            .to_string()
            .contains("--kv-graft"));
        assert!(require_ordinary_document(Path::new("Qwen/Qwen4-35B-A3B:BF16")).is_err());
    }
}
