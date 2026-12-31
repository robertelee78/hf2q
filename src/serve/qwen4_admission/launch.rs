use super::*;
use crate::{
    calibrate::{span, CalibrateConfig},
    core::qwen4_encoding::Qwen4Tokenizer,
    inference::glp::GlpHookPoint,
    serve::{
        api::{qwen4, AppState, ServerConfig},
        screen::{Live, Screen},
        speed_line,
        startup_progress::LoadObserver,
        ChatParentLifeline, ChatStartupProgress,
    },
};
use std::net::TcpListener;

/// Settings of the older Qwen drafters, which Qwen4 does not have.
fn refuse_old_drafter_settings() -> Result<()> {
    for name in [
        "HF2Q_QWEN_SPECULATION_ROUTE",
        "HF2Q_QWEN_JOINT_MTP",
        "HF2Q_QWEN_JOINT_MMA",
    ] {
        if let Some(value) = std::env::var_os(name) {
            ensure!(
                value == "off" || value == "0",
                "{name} is not supported with Qwen4; unset it"
            );
        }
    }
    Ok(())
}

/// The name clients use: the file name without its split and extension.
fn id(path: &Path) -> Result<String> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.contains(char::is_control))
        .context("the model needs a printable file name")?;
    let name = name.strip_suffix(".hf2q.json").unwrap_or(name);
    let name = name.strip_suffix(".gguf").unwrap_or(name);
    let whole = name.split_once("-00001-of-").map_or(name, |(whole, _)| whole);
    ensure!(!whole.is_empty(), "the model needs a file name");
    Ok(whole.to_owned())
}

pub(in crate::serve) fn serve(
    args: &cli::ServeArgs,
    server: ServerConfig,
    defaults: Option<&ServeDefaultsV2>,
    chat: Option<(TcpListener, ChatParentLifeline)>,
    progress: Option<ChatStartupProgress>,
    (screen, loading): (Screen, LoadObserver),
    images_asked_for: bool,
) -> Result<()> {
    refuse_old_drafter_settings()?;
    ensure!(
        args.embedding_model.is_none(),
        "Qwen4 cannot share a server with an --embedding-model yet"
    );
    ensure!(
        !matches!(args.overflow_policy, Some(cli::OverflowPolicyArg::TruncateLeft)),
        "Qwen4 does not support --overflow-policy truncate-left"
    );
    ensure!(server.port > 0, "Qwen4 requires a nonzero port");
    let (mut config, fixed) = resolve(&args.planning, defaults, args.lcp_resume_budget.as_deref())?;
    config.config_path.clone_from(&args.config);
    config.tokenizer_path.clone_from(&args.tokenizer);
    config.dwq_overlay_path.clone_from(&args.dwq_overlay);
    config.kv_graft_path.clone_from(&args.kv_graft);
    config.glp_reference.clone_from(&args.glp);
    config.glp_alpha = args.glp_alpha;
    config.queue_capacity = args.queue_capacity.clamp(1, 32);
    validate_options(&config)?;
    let fewer = fit_slots(&mut config);
    // Keep the actual bound socket through activation, not a check then
    // a second bind. Nothing is loaded on a port conflict.
    let (listener, mut chat) = match chat {
        Some((listener, chat)) => (listener, Some(chat)),
        None => {
            let listener = TcpListener::bind((server.host.as_str(), server.port))
                .with_context(|| format!("bind {}:{}", server.host, server.port))?;
            (listener, None)
        }
    };
    let path = args.model.as_deref().context("Qwen4 needs a model file")?;
    let companions::Found { files, mut notes } = open(path, args.mmproj.as_deref())?;
    check_glp(&files, &mut config)?;
    let tokenizer = Qwen4Tokenizer::from_gguf(files.text())?;
    let (files, decision, reservation) = fit(files, path, &config, fixed, images_asked_for, &mut notes)?;
    drop(reservation);
    if args.experimental_qwen4_preflight {
        println!(
            "{}",
            serde_json::json!({
                "schema":"hf2q.qwen4exp.launch.v2", "model":id(path)?,
                "identity":hex::encode(files.identity()), "admission":decision, "notes":notes,
                "address":listener.local_addr()?.to_string(),
            })
        );
        return Ok(());
    }
    let images_off = notes.iter().find_map(|note| note.strip_prefix(IMAGES_OFF))
        // The general answer already says how to give one.
        .filter(|reason| !reason.starts_with("no projector")).map(str::to_owned);
    let facts = if args.quiet {
        if let Some(reason) = &images_off {
            tracing::warn!("{IMAGES_OFF}{reason}");
        }
        String::new()
    } else {
        let mut lines = vec![describe(&files), decision.summary()];
        lines.extend(fewer.map(str::to_owned));
        lines.extend(notes);
        lines.push("When a conversation outgrows the context, requests are refused.\n".into());
        lines.join("\n")
    };
    decision.pin(&mut config);
    let model = qwen4::Model {
        id: id(path)?,
        path: path.to_owned(),
        quant: quant(&files),
        images_off,
        files,
        context: decision.context_per_slot,
        peak: decision.bytes.peak,
    };
    let live = Live {
        model: model.id.clone(),
        family: crate::arch::entries::qwen4exp::ENTRY.arch.into(),
        offer: speed_line::offer(model.files.drafting(), Some(model.context), decision.slots),
    };
    let ready = (!args.quiet).then(|| model.id.clone());
    let state = AppState::new_for_serve(server, false, config.queue_capacity, None)?;
    qwen4::serve(listener, state, config, model, tokenizer, async move |listener| {
        // `hf2q chat` waits for both before it asks anything.
        drop(loading);
        drop(progress);
        let address = listener.local_addr()?;
        if let Some(chat) = chat.as_mut() {
            chat.publish_ready(address.port())?;
        }
        screen
            .listening(listener, true, Some(live), || {
                if let Some(id) = ready {
                    eprint!("{facts}");
                    eprintln!("Ready: http://{address}/v1 (model {id})");
                }
            })
            .await
    })
}

pub(in crate::serve) fn generate(args: cli::GenerateArgs) -> Result<()> {
    refuse_old_drafter_settings()?;
    ensure!(
        args.tokenizer.is_none() && args.config.is_none()
            && args.chat_template.is_none() && args.chat_template_file.is_none(),
        "Qwen4 generate does not support --tokenizer, --config or chat template overrides"
    );
    ensure!(
        args.mmproj.is_none() && args.image.is_none(),
        "Qwen4 generate is text only; send images to `hf2q serve`"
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
    // A token is at least one byte, so this always holds prompt and answer.
    let enough = (prompt.len() + args.max_tokens + 1024).next_power_of_two();
    let context = args.ctx.unwrap_or(enough.clamp(8192, 1 << 20) as u32);
    let config = EngineConfig {
        experimental_qwen4_ple: args.experimental_qwen4_ple,
        requested_context: operator_settings::requested_context(Some(context), None)
            .map_err(anyhow::Error::msg)?,
        engine_mode: EngineMode::SerialFifo,
        // One-shot generation owns no spill store or cross-request registry.
        slot_spill_budget_bytes: Some(0),
        lcp_resume_budget: crate::serve::kv_persist::lcp_registry::LcpResumeBudget::from_bytes(0),
        ..Default::default()
    };
    let companions::Found { files, mut notes } = open(&args.model, None)?;
    let files = files.with_projector(None);
    // The others are about pictures, which this command does not take.
    notes.retain(|note| note.starts_with("Drafting: off"));
    let fixed = Fixed { context: true, slots: true };
    let (files, decision, reservation) = fit(files, &args.model, &config, fixed, false, &mut notes)?;
    for note in notes {
        eprintln!("{note}");
    }
    let tokenizer = Qwen4Tokenizer::from_gguf(files.text())?;
    let body = serde_json::json!({
        "model":"qwen4exp", "messages":[{"role":"user","content":prompt}],
        "max_tokens":args.max_tokens, "temperature":args.temperature, "top_p":args.top_p,
        "top_k":args.top_k, "min_p":args.min_p, "repetition_penalty":args.repetition_penalty,
        "reasoning_effort":if args.no_thinking { "off" } else { "high" },
    });
    qwen4::generate(
        runtime(decision, reservation, files)?,
        tokenizer,
        &serde_json::to_vec(&body)?,
    )
}

/// `hf2q calibrate`: one direction per layer at the residual hook.
pub(crate) fn calibrate(cfg: &CalibrateConfig) -> Result<()> {
    refuse_old_drafter_settings()?;
    let hook = GlpHookPoint::ResidualStreamPostLayer;
    ensure!(
        cfg.hook_point.is_none_or(|h| h == hook)
            && cfg.capture_site.is_none_or(|s| s.as_hook_point() == hook),
        "hf2q calibrates Qwen4 at --hook-point residual only"
    );
    ensure!(
        cfg.refusal_prefix.is_none()
            && cfg.compliance_prefix == CalibrateConfig::default().compliance_prefix,
        "Qwen4 is calibrated from prompts alone; it takes no refusal or compliance prefix"
    );
    ensure!(cfg.alpha.is_finite() && cfg.alpha > 0.0, "calibration needs a positive --alpha");
    let config = EngineConfig {
        requested_context: operator_settings::requested_context(Some(8192), None)
            .map_err(anyhow::Error::msg)?,
        engine_mode: EngineMode::SerialFifo,
        slot_spill_budget_bytes: Some(0),
        lcp_resume_budget: crate::serve::kv_persist::lcp_registry::LcpResumeBudget::from_bytes(0),
        ..Default::default()
    };
    let companions::Found { files, mut notes } = open(&cfg.model, None)?;
    let files = files.with_projector(None);
    let finding = glp::checkpoint::identify(files.text())?;
    eprintln!("[calibrate] {}", finding.text);
    let fixed = Fixed { context: true, slots: true };
    let (files, decision, reservation) = fit(files, &cfg.model, &config, fixed, false, &mut notes)?;
    let tokenizer = Qwen4Tokenizer::from_gguf(files.text())?;
    let target = span::Target {
        family: "qwen4exp",
        hook,
        streams: Some("mean"),
        checkpoint: finding.label(),
    };
    qwen4::calibrate(runtime(decision, reservation, files)?, tokenizer, |model| {
        span::run(cfg, model, &target)
    })
}
