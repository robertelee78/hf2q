//! Public GGUF adapters. No source descriptor, profile, server subprocess or
//! HTTP round trip participates in ordinary serving or one-shot generation.
use super::*;
use crate::{
    cli,
    inference::models::inkling2_loop::{forward::draft, vision::Tower},
};
use mlx_native::gguf::GgufFile;
use std::{io::Write, path::Path};

fn validate_speculation_policy() -> Result<()> {
    use crate::serve::dflash2_policy as policy;
    let request = std::env::var(policy::DFLASH2_ENV).ok();
    ensure!(
        policy::parse_policy(request.as_deref()).map_err(anyhow::Error::msg)?
            != policy::PolicyRequest::Required
            && std::env::var_os(policy::DFLASH2_CONFIG_ENV).is_none()
            && std::env::var_os(policy::DFLASH2_WEIGHTS_ENV).is_none(),
        "Inkling public decoding does not support required DFlash2 policy or external DFlash2 configuration; native public drafter transactions are not enabled"
    );
    Ok(())
}

fn vocabulary(file: &GgufFile, override_path: Option<&Path>) -> Result<Arc<Vocabulary>> {
    let tokenizer = InklingTokenizer::from_gguf(file)?;
    if let Some(path) = override_path {
        tokenizer.validate_override(path)?;
    }
    Ok(Arc::new(Vocabulary::new(tokenizer)?))
}

fn model(file: &GgufFile, path: &Path, image: bool) -> RuntimeModel {
    let id = file
        .metadata_string("general.name")
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| crate::serve::pool_key_for_path(path));
    let mut aliases = vec![
        ALIAS.into(),
        REPO.into(),
        path.to_string_lossy().into_owned(),
    ];
    for value in [path.file_name(), path.file_stem()].into_iter().flatten() {
        aliases.push(value.to_string_lossy().into_owned());
    }
    aliases.retain(|name| name != &id);
    aliases.sort_unstable();
    aliases.dedup();
    RuntimeModel {
        id,
        aliases,
        image,
        public: true,
        owned_by: file
            .metadata_string("general.organization")
            .unwrap_or("external")
            .to_owned(),
    }
}

fn report_companions(projector: Option<&Path>, drafter: Option<&Path>) {
    if projector.is_none() || drafter.is_none() {
        eprintln!("Inkling companions: projector={}, drafter={} (text decoding does not require companions)",
            if projector.is_some() { "available" } else { "unavailable" },
            if drafter.is_some() { "available, not engaged" } else { "unavailable" });
    } else {
        eprintln!(
            "Inkling projector and drafter available; speculative engagement is not enabled"
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn serve_public(
    args: &cli::ServeArgs,
    mut app: AppState,
    file: GgufFile,
    context: usize,
    kv_ceiling: Option<u64>,
    launch_alias: Option<&str>,
    projector: Option<&Path>,
    rt: &Runtime,
    listener: tokio::net::TcpListener,
    ready: impl FnOnce(&tokio::net::TcpListener, &str, u32) -> Result<()>,
) -> Result<()> {
    check_gate()?;
    validate_speculation_policy()?;
    let path = args.model.as_deref().context("missing Inkling model")?;
    let slots = match app.config.engine_mode {
        super::super::super::engine::EngineMode::SerialFifo => 1,
        super::super::super::engine::EngineMode::SlotAware { max_slots } => max_slots as usize,
    };
    ensure!(
        (1..=4).contains(&slots),
        "Inkling supports --max-slots 1..4"
    );
    ensure!(
        app.config.queue_capacity > 0,
        "--queue-capacity must be positive"
    );
    let address = listener.local_addr()?;
    let config = Arc::make_mut(&mut app.config);
    config.default_overflow_policy = crate::serve::api::schema::OverflowPolicy::Reject;
    config.port = address.port();
    let auth_token = app.config.auth_token.clone();
    let vocab = vocabulary(&file, args.tokenizer.as_deref())?;
    let weight_identity = Target::public_weight_identity(&file)?;
    let glp = args
        .glp
        .as_deref()
        .map(|reference| {
            crate::serve::inkling_public::load_glp(
                reference,
                path,
                &file,
                args.glp_alpha,
                &weight_identity,
            )
        })
        .transpose()?;
    let report = glp.as_ref().map(GlpReport::from);
    let drafter = draft::Public::discover(path, &file)?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let (targets, tower) = Target::load_public_serving(
        &worker,
        path,
        &file,
        context,
        slots,
        app.config.queue_capacity,
        glp,
        projector,
        drafter.as_deref(),
        kv_ceiling,
        &weight_identity,
        vocab.tokenizer.semantic_identity(),
    )?;
    report_companions(args.mmproj.as_deref(), drafter.as_deref());
    let mut model = model(&file, path, tower.is_some());
    if let Some(alias) = launch_alias {
        if !model.accepts(alias) {
            model.aliases.push(alias.to_owned());
        }
    }
    let id = model.id.clone();
    let gate = Arc::new(activation::Gate::new(
        targets[0].identity().to_owned(),
        false,
        0,
    ));
    gate.publish(report);
    let (router, mut jobs) = activate(
        app,
        context,
        slots,
        false,
        gate,
        Defaults::default(),
        vocab.clone(),
        "native-public-gguf",
        String::new(),
        model,
    )?;
    let stopping = Arc::new(AtomicBool::new(false));
    let stop = stopping.clone();
    let (worker_stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let (mut on_term, mut on_int) = rt.block_on(async {
        std::io::Result::Ok((
            signal(SignalKind::terminate())?,
            signal(SignalKind::interrupt())?,
        ))
    })?;
    ready(&listener, &id, slots as u32)?;
    let server = rt.spawn(async move {
        let stop_on_signal = stop.clone();
        let result = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = on_term.recv() => (),
                    _ = on_int.recv() => (),
                    _ = stopped => (),
                }
                stop_on_signal.store(true, Relaxed);
            })
            .await;
        stop.store(true, Relaxed);
        result
    });
    let health = rt.spawn(async move {
        match crate::serve::await_direct_http_health(address, auth_token.as_deref()).await {
            Ok(()) => crate::serve::operator_ui::http_ready(),
            Err(error) => tracing::warn!(%error, "Inkling HTTP readiness was not observed"),
        }
    });
    let result = admission::serve(targets, |targets| {
        schedule::run(
            targets, tower, None, &mut jobs, &vocab, &stopping, &mut None, &mut None,
        )
    })
    .and_then(|()| {
        if let Some(error) = crate::inference::device_settle::take_thread_unsettled() {
            anyhow::bail!("Inkling queue did not settle: {error}");
        }
        Ok(())
    });
    stopping.store(true, Relaxed);
    if let Err(error) = &result {
        crate::serve::operator_ui::engine_unhealthy(format!("Inkling worker failed: {error:#}"));
    }
    let _ = worker_stop.send(());
    let result = rt
        .block_on(supervise(jobs, result, server, &AtomicBool::new(false)))
        .map(|_| ());
    health.abort();
    result
}

struct Measurement {
    prompt: usize,
    generated: usize,
    prefill_seconds: f64,
    decode_seconds: f64,
}

fn consume(mut rx: mpsc::Receiver<GenerationEvent>, display: bool) -> Result<Measurement> {
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    let mut thought = false;
    while let Some(event) = rx.blocking_recv() {
        match event {
            GenerationEvent::Delta { kind, text } => {
                if display {
                    match kind {
                        DeltaKind::Reasoning => {
                            if !thought {
                                writeln!(stderr, "[reasoning]")?;
                                thought = true;
                            }
                            write!(stderr, "{text}")?;
                            stderr.flush()?;
                        }
                        DeltaKind::Content => {
                            if thought {
                                writeln!(stderr, "\n[/reasoning]")?;
                                thought = false;
                            }
                            write!(stdout, "{text}")?;
                            stdout.flush()?;
                        }
                    }
                }
            }
            GenerationEvent::Done {
                prompt_tokens,
                completion_tokens,
                stats,
                ..
            } => {
                if display {
                    if thought {
                        writeln!(stderr, "\n[/reasoning]")?;
                    }
                    writeln!(stdout)?;
                }
                return Ok(Measurement {
                    prompt: prompt_tokens,
                    generated: completion_tokens,
                    prefill_seconds: stats
                        .prefill_time_secs
                        .context("missing native prefill timing")?,
                    decode_seconds: stats
                        .decode_time_secs
                        .context("missing native decode timing")?,
                });
            }
            GenerationEvent::Error(error) => anyhow::bail!("Inkling generation failed: {error}"),
            _ => anyhow::bail!("unexpected non-text event in Inkling CLI generation"),
        }
    }
    anyhow::bail!("Inkling worker closed without completing generation")
}

pub(crate) fn generate_public(args: cli::GenerateArgs, file: GgufFile) -> Result<()> {
    check_gate()?;
    validate_speculation_policy()?;
    for (set, name) in [
        (
            args.ignore_eos,
            "--ignore-eos (native message termination is mandatory)",
        ),
        (
            args.speculative,
            "--speculative (public drafter transactions are not enabled)",
        ),
        (
            args.kv_bits.is_some(),
            "--kv-bits (Inkling uses native BF16 cache state)",
        ),
        (
            args.chat_template.is_some(),
            "--chat-template (Inkling uses native messages)",
        ),
        (
            args.chat_template_file.is_some(),
            "--chat-template-file (Inkling uses native messages)",
        ),
    ] {
        ensure!(!set, "Inkling public generation does not support {name}");
    }
    crate::serve::inkling_public::validate_config(args.config.as_deref(), &file)?;
    let vocab = vocabulary(&file, args.tokenizer.as_deref())?;
    let maximum = file
        .metadata_u32("inkling2_loop.context_length")
        .context("missing Inkling context length")? as usize;
    let prompt = crate::serve::resolve_prompt(&args)?;
    let content = if let Some(image) = &args.image {
        ensure!(
            args.mmproj.is_some(),
            "--image requires an available --mmproj projector"
        );
        use base64::{engine::general_purpose::STANDARD, Engine};
        let size = image.metadata()?.len();
        ensure!(
            size <= 6 * 1024 * 1024,
            "--image exceeds the native input limit of 6 MiB"
        );
        let bytes =
            crate::core::bounded_file::StableRegularFile::open_operator_path_exact(image, size)?
                .context("--image must be a stable regular file")?
                .read_bounded(6 * 1024 * 1024)?
                .context("--image changed or exceeds the native input limit of 6 MiB")?;
        let mime = match image::guess_format(&bytes).context("identify --image format")? {
            image::ImageFormat::Png => "image/png",
            image::ImageFormat::Jpeg => "image/jpeg",
            format => anyhow::bail!("Inkling --image supports PNG/JPEG, not {format:?}"),
        };
        json!([{"type":"text","text":prompt},
            {"type":"image_url","image_url":{"url":format!("data:{mime};base64,{}", STANDARD.encode(bytes))}}])
    } else {
        json!(prompt)
    };
    let mut body = json!({"model":ALIAS,"messages":[{"role":"user","content":content}],
        "max_tokens":args.max_tokens,"temperature":args.temperature,"top_p":args.top_p,
        "top_k":args.top_k,"min_p":args.min_p,"repetition_penalty":args.repetition_penalty});
    if args.no_thinking {
        body["enable_thinking"] = json!(false);
    }
    if args.enable_thinking {
        body["enable_thinking"] = json!(true);
    }
    let body = serde_json::to_vec(&body)?;
    let config = ServerConfig::default();
    let defaults = Defaults::default();
    let prepare = || {
        request::prepare(&body, maximum, &defaults, &vocab, &config)
            .map_err(|error| anyhow::anyhow!("{}", error.error.message))
    };
    let first = prepare()?;
    let context = args.ctx.map(|ctx| ctx as usize).unwrap_or(
        first
            .prompt
            .len()
            .checked_add(args.max_tokens)
            .context("Inkling context overflow")?,
    );
    ensure!(
        context <= maximum && context >= first.prompt.len() + args.max_tokens,
        "--ctx must contain the native prompt and --max-tokens within declared context {maximum}"
    );
    let runs = if args.benchmark {
        crate::serve::BENCH_NUM_RUNS
    } else {
        1
    };
    let weight_identity = Target::public_weight_identity(&file)?;
    let drafter = draft::Public::discover(&args.model, &file)?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let (targets, tower): (_, Option<Tower>) = Target::load_public_serving(
        &worker,
        &args.model,
        &file,
        context,
        1,
        runs,
        None,
        args.mmproj.as_deref(),
        drafter.as_deref(),
        None,
        &weight_identity,
        vocab.tokenizer.semantic_identity(),
    )?;
    report_companions(args.mmproj.as_deref(), drafter.as_deref());
    let (send, mut jobs) = mpsc::channel(runs);
    let mut receivers = Vec::with_capacity(runs);
    let outstanding = Arc::new(AtomicUsize::new(0));
    let mut first = Some(first);
    for run in 0..runs {
        let req = match first.take() {
            Some(req) => req,
            None => prepare()?,
        };
        let (delivery, rx) = Delivery::new(Instant::now(), 0, outstanding.clone());
        send.try_send(Job {
            id: format!("generate-{run}"),
            req,
            session: None,
            delivery,
            projected: Vec::new(),
        })
        .map_err(|_| anyhow::anyhow!("Inkling CLI queue admission failed"))?;
        receivers.push(rx);
    }
    drop(send);
    let measurements = std::thread::scope(|scope| -> Result<_> {
        let display = !args.benchmark;
        let output = scope.spawn(move || {
            receivers
                .into_iter()
                .map(|rx| consume(rx, display))
                .collect::<Result<Vec<_>>>()
        });
        let stopping = AtomicBool::new(false);
        let execution = admission::serve(targets, |targets| {
            schedule::run(
                targets, tower, None, &mut jobs, &vocab, &stopping, &mut None, &mut None,
            )
        });
        // Close even reserved deliveries before joining a failed consumer.
        jobs.close();
        while jobs.try_recv().is_ok() {}
        let output = output
            .join()
            .map_err(|_| anyhow::anyhow!("Inkling output thread failed"))?;
        execution?;
        if let Some(error) = crate::inference::device_settle::take_thread_unsettled() {
            anyhow::bail!("Inkling generation did not settle: {error}");
        }
        output
    })?;
    if args.benchmark {
        let generated = measurements.iter().map(|m| m.generated).collect::<Vec<_>>();
        let prefill = measurements
            .iter()
            .map(|m| m.prompt as f64 / m.prefill_seconds)
            .collect::<Vec<_>>();
        let decode = measurements
            .iter()
            .map(|m| m.generated as f64 / m.decode_seconds)
            .collect::<Vec<_>>();
        crate::serve::print_benchmark_summary(
            &args.model,
            measurements[0].prompt,
            &generated,
            Some(&prefill),
            &decode,
            &[],
        );
    } else {
        let m = &measurements[0];
        eprintln!(
            "Inkling decode: {} tokens in {:.2}s ({:.3} tok/s)",
            m.generated,
            m.decode_seconds,
            m.generated as f64 / m.decode_seconds
        );
    }
    Ok(())
}
