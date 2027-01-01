//! Public GGUF adapters. No source descriptor, profile, server subprocess or
//! HTTP round trip participates in ordinary serving or one-shot generation.
use super::*;
use crate::{cli, inference::models::inkling2_loop::vision::Tower};
use mlx_native::gguf::GgufFile;
use std::{io::Write, path::Path};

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

fn projector(path: Option<&Path>, automatic: bool, context: usize) -> Result<Option<GgufFile>> {
    let Some(path) = path else { return Ok(None) };
    let load = || -> Result<GgufFile> {
        let file = GgufFile::open(path)?;
        Tower::public_resources(
            &file,
            context.min(crate::inference::models::inkling2_loop::MAX_IMAGE_TOKENS),
        )?;
        Ok(file)
    };
    match load() {
        Ok(file) => Ok(Some(file)),
        Err(error) if automatic => {
            crate::serve::images_line::off(&format!("{error:#}"));
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn report_companions(projector: &str) {
    tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "{projector}");
}

struct TokenCount(usize);

impl std::fmt::Display for TokenCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0 >= 1000 {
            write!(f, "{},{:03}", Self(self.0 / 1000), self.0 % 1000)
        } else {
            write!(f, "{}", self.0)
        }
    }
}

fn geometry_line(
    geometry: &admission::PublicGeometry,
    requested_context: usize,
    requested_slots: usize,
) -> String {
    let admission::PublicGeometry {
        capacity,
        slots,
        eager_kv_bytes,
        checkpoint_bytes,
        total_bytes,
        host_budget_bytes,
        metal_budget_bytes,
        projector,
        projector_dropped,
        drafter_dropped,
        drafter_constraint,
        reason,
        constraint,
    } = geometry;
    let budget = *host_budget_bytes.min(metal_budget_bytes);
    tracing::debug!(
        capacity,
        slots,
        eager_kv_bytes,
        checkpoint_bytes,
        total_bytes,
        host_budget_bytes,
        metal_budget_bytes,
        projector,
        projector_dropped,
        drafter_dropped,
        drafter_constraint = ?drafter_constraint,
        reason,
        constraint = ?constraint,
        "Inkling admission"
    );
    let kv_limited = constraint
        .as_deref()
        .is_some_and(|text| text.contains("KV budget"));
    let reduced = constraint.as_deref().map_or(String::new(), |text| {
        let why = if kv_limited {
            "--kv-cache-budget allows"
        } else if text.contains("maxBufferLength") {
            "macOS allows in one piece"
        } else if host_budget_bytes <= metal_budget_bytes {
            "is free now"
        } else {
            "macOS lets the GPU use"
        };
        format!(
            ". Reduced from {requested_slots} slots with {} tokens each, which need more memory than {why}.",
            TokenCount(requested_context)
        )
    });
    let advice = if *capacity >= requested_context {
        ""
    } else if kv_limited && *slots > 1 {
        " For longer context use --max-slots 1 or raise --kv-cache-budget."
    } else if kv_limited {
        " For longer context raise --kv-cache-budget."
    } else if *slots > 1 {
        " For longer context use --max-slots 1."
    } else {
        ""
    };
    let companion = if *projector_dropped {
        " Automatic projector dropped to keep usable context."
    } else {
        ""
    };
    format!(
        "Memory: {:.1} GB reserved of {:.1} GB available{reduced}{advice}{companion}",
        *total_bytes as f64 / 1_000_000_000.0,
        budget as f64 / 1_000_000_000.0,
    )
}

fn persistence(root: Option<&Path>, budget: Option<u64>, prepare: bool) -> Option<Archive> {
    let root = root?;
    let open = || -> Result<Option<Archive>> {
        ensure!(
            !root.as_os_str().is_empty(),
            "--kv-persist PATH cannot be empty"
        );
        let directory = archive_root(root)?.join("inkling2-loop-g3-v1");
        match directory.symlink_metadata() {
            Ok(meta) => ensure!(meta.is_dir(), "invalid Inkling spill directory"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
        // Explicit outside keys remain available to proof/harness runs,
        // but ordinary serving provisions its own independent private key.
        let override_key = env::var_os("HF2Q_INKLING_ARCHIVE_KEY_FILE")
            .map(|path| archive_key(root, Path::new(&path)))
            .transpose()?;
        if !prepare {
            if override_key.is_none() {
                private_key::preview(root)?;
            }
            return Ok(None);
        }
        let key = match override_key {
            Some(key) => key,
            None => private_key::prepare(root)?,
        };
        let budget = budget.filter(|&bytes| bytes > 0).unwrap_or(u64::MAX);
        Ok(Some(Archive::open(root, budget, key)?))
    };
    match open() {
        Ok(archive) => archive,
        Err(error) => {
            tracing::warn!("Inkling persistence unavailable; using memory-only: {error}");
            None
        }
    }
}

/// `hf2q info`: the checks and the plan of `serve`, without loading weights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn info_public(
    args: &cli::InfoArgs,
    file: &GgufFile,
    projector_path: Option<&Path>,
    automatic_projector: bool,
    context: usize,
    context_explicit: bool,
    slots: usize,
    kv_ceiling: Option<u64>,
    persist_budget: Option<u64>,
) -> Result<()> {
    check_gate()?;
    let _ = persistence(
        args.planning.kv_persist_path.as_deref(),
        persist_budget,
        false,
    );
    vocabulary(file, None)?;
    let glp = args
        .glp
        .as_deref()
        .map(|reference| {
            crate::inference::glp::discovery::load_inkling_glp(
                reference,
                args.glp_alpha,
                file,
                Some("info"),
            )
        })
        .transpose()?;
    let device = MlxDevice::new()?;
    let projector = projector(projector_path, automatic_projector, context)?;
    let (preflight, found_drafter) = drafter::prepare(
        &device,
        file,
        &args.model,
        admission::PublicRequest {
            capacity: context,
            context_explicit,
            slots,
            slots_explicit: args.planning.max_slots.is_some(),
            queue: ServerConfig::default().queue_capacity,
            kv_ceiling,
        },
    )?;
    let geometry = Target::plan_public(
        &device,
        &args.model,
        preflight,
        glp.is_some(),
        projector.as_ref(),
        automatic_projector,
    )?;
    let offer = crate::serve::speed_line::offer(false, Some(geometry.capacity), geometry.slots as u32);
    println!("Context: {offer}");
    println!("{}", geometry_line(&geometry, context, slots));
    if let Some(found) = found_drafter {
        if let Some(reason) = &geometry.drafter_constraint {
            println!("Drafting: unavailable; {reason}");
        } else {
            println!("Drafting: available; {}", found.path.display());
        }
    } else {
        println!("Drafting: unavailable; no usable drafter beside the model");
    }
    if let Some(path) =
        projector_path.filter(|_| projector.is_some() && !geometry.projector_dropped)
    {
        println!("Images: on; {}", path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn serve_public(
    args: &cli::ServeArgs,
    mut app: AppState,
    file: GgufFile,
    context: usize,
    context_explicit: bool,
    kv_ceiling: Option<u64>,
    launch_alias: Option<&str>,
    projector_path: Option<&Path>,
    automatic_projector: bool,
    rt: &Runtime,
    listener: tokio::net::TcpListener,
    ready: impl FnOnce(&tokio::net::TcpListener, &str, u32, usize, bool) -> Result<()>,
) -> Result<()> {
    check_gate()?;
    let archive = persistence(
        app.engine_config_template.kv_persist_dir.as_deref(),
        Some(app.engine_config_template.kv_persist_budget_bytes),
        true,
    );
    let path = args.model.as_deref().context("missing Inkling model")?;
    let slots = match app.config.engine_mode {
        super::super::super::engine::EngineMode::SerialFifo => 1,
        super::super::super::engine::EngineMode::SlotAware { max_slots } => max_slots as usize,
    };
    ensure!(
        (1..=8).contains(&slots),
        "Inkling supports --max-slots 1..8"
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
    let device = MlxDevice::new()?;
    let projector_file = projector(projector_path, automatic_projector, context)?;
    let companion_warning = automatic_projector && projector_file.is_none();
    let slots_explicit = args.planning.max_slots.is_some();
    let (preflight, found_drafter) = drafter::prepare(
        &device,
        &file,
        path,
        admission::PublicRequest {
            capacity: context,
            context_explicit,
            slots,
            slots_explicit,
            queue: app.config.queue_capacity,
            kv_ceiling,
        },
    )?;
    // Hash before the single live fit/reserve: its read/cache effects must be
    // reflected in the memory sample used by the actual placement lease.
    let weight_identity = preflight.weight_identity()?;
    let glp = args
        .glp
        .as_deref()
        .map(|reference| {
            crate::inference::glp::discovery::load_inkling_glp(
                reference,
                args.glp_alpha,
                &file,
                Some(&weight_identity),
            )
        })
        .transpose()?;
    let report = glp.as_ref().map(GlpReport::from);
    let worker = Worker::new(&device);
    let (mut targets, tower, geometry) = Target::load_public_serving(
        &worker,
        path,
        preflight,
        glp,
        projector_file.as_ref(),
        automatic_projector,
        &weight_identity,
        vocab.tokenizer.semantic_identity(),
    )?;
    tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "{}", geometry_line(&geometry, context, slots));
    let drafting = drafter::attach(found_drafter, &geometry, &mut targets)?;
    let context = geometry.capacity;
    let slots = geometry.slots;
    let config = Arc::make_mut(&mut app.config);
    if matches!(
        config.engine_mode,
        super::super::super::engine::EngineMode::SlotAware { .. }
    ) {
        config.engine_mode = super::super::super::engine::EngineMode::SlotAware {
            max_slots: slots.try_into().context("Inkling slot count overflow")?,
        };
    }
    if !companion_warning && !geometry.projector_dropped {
        let name = projector_path
            .filter(|_| tower.is_some())
            // A retained file is opened through its descriptor, which has no name.
            .map(|path| crate::serve::images_line::on(args.mmproj.as_deref().unwrap_or(path), ""));
        report_companions(name.as_deref().unwrap_or("Images: off; no projector (mmproj) file next to the model"));
    }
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
        archive.is_some(),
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
    targets[0].warm()?;
    ready(&listener, &id, slots as u32, context, drafting)?;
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
                tokio::spawn(crate::serve::quit_when_asked_again());
            })
            .await;
        stop.store(true, Relaxed);
        result
    });
    rt.block_on(async { crate::serve::screen::ready_when_healthy(address, auth_token) });
    let result = admission::serve(targets, |targets| {
        schedule::run(
            targets, tower, archive, &mut jobs, &vocab, &stopping, &mut None, &mut None,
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

pub(crate) fn generate_public(mut args: cli::GenerateArgs, file: GgufFile) -> Result<()> {
    check_gate()?;
    let automatic_projector = args.mmproj.is_none();
    let mut companion_warning = false;
    if automatic_projector {
        match crate::serve::managed_artifacts::resolve_local_path_projector(&args.model) {
            Ok(path) => args.mmproj = path,
            Err(error) => {
                crate::serve::images_line::off(&format!("{error:#}"));
                companion_warning = true;
            }
        }
    }
    for (set, name) in [
        (
            args.ignore_eos,
            "--ignore-eos (native message termination is mandatory)",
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
    crate::inference::models::inkling2_loop::forward::validate_public(&file)?;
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
    let projector_file = projector(args.mmproj.as_deref(), automatic_projector, context)?;
    companion_warning |= args.mmproj.is_some() && projector_file.is_none();
    ensure!(
        args.image.is_none() || projector_file.is_some(),
        "image request requires a usable Inkling projector"
    );
    // This worker has no session recovery or persistent checkpoints. A local
    // nonce isolates its transient state without reading every weight to hash it.
    let weight_identity = format!("one-shot:{}", uuid::Uuid::new_v4());
    let device = MlxDevice::new()?;
    let (preflight, found_drafter) = drafter::prepare(
        &device,
        &file,
        &args.model,
        admission::PublicRequest {
            capacity: context,
            context_explicit: true,
            slots: 1,
            slots_explicit: true,
            queue: runs,
            kv_ceiling: None,
        },
    )?;
    let worker = Worker::new(&device);
    let (mut targets, tower, geometry) = Target::load_public_serving(
        &worker,
        &args.model,
        preflight,
        None,
        projector_file.as_ref().filter(|_| args.image.is_some()),
        false,
        &weight_identity,
        vocab.tokenizer.semantic_identity(),
    )?;
    eprintln!("{}", geometry_line(&geometry, context, 1));
    drafter::attach(found_drafter, &geometry, &mut targets)?;
    if !companion_warning {
        report_companions(if tower.is_some() {
            "Images: on"
        } else if projector_file.is_some() {
            "Images: not needed, the request has none"
        } else {
            "unavailable"
        });
    }
    ensure!(
        args.image.is_none() || tower.is_some(),
        "image request requires a usable Inkling projector"
    );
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
