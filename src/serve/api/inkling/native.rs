//! Experimental loopback-only graph consumer. The owner binds before loading and
//! runs all Metal operations on this thread. A HUP drains the current queue,
//! drops the bank and re-enters exactly the initial activation path.
use super::*;
use crate::{
    cli::InklingControlArgs,
    core::inkling_encoding::InklingTokenizer,
    inference::glp::discovery::load_inkling_glp,
    inference::models::inkling2_loop::forward::{
        admission,
        recovery::{Archive, Receipt, Recovery, Turn},
        Target, Worker,
    },
    serve::api::{sse::StreamStats, state::ServerConfig},
};
use anyhow::Context;
use mlx_native::MlxDevice;
use sha2::{Digest, Sha256};
use std::{env, fs::File, os::unix::fs::OpenOptionsExt, sync::atomic::AtomicBool, time::Duration};
use tokio::{
    runtime::Runtime,
    signal::unix::{signal, SignalKind},
};

fn archive(args: &InklingControlArgs) -> Result<Option<Archive>> {
    let (root, key, budget) = match (&args.archive, &args.archive_key_file, args.archive_bytes) {
        (None, None, None) => return Ok(None),
        (Some(root), Some(key), Some(n)) => (root, key, n),
        _ => anyhow::bail!("archive requires a key and a byte quota"),
    };
    Ok(Some(Archive::open(root, budget, archive_key(root, key)?)?))
}

// Resolve an absent destination without creating it: `info` validates the
// same key/root policy as serve while remaining a read-only preview.
fn archive_root(path: &std::path::Path) -> Result<std::path::PathBuf> {
    match path.canonicalize() {
        Ok(path) => {
            ensure!(path.is_dir(), "Inkling archive root is not a directory");
            Ok(path)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let absolute = std::path::absolute(path)?;
            let parent = absolute
                .parent()
                .context("missing Inkling archive parent")?;
            Ok(archive_root(parent)?.join(
                absolute
                    .file_name()
                    .context("invalid Inkling archive root")?,
            ))
        }
        Err(error) => Err(error.into()),
    }
}

fn archive_key(root: &std::path::Path, key: &std::path::Path) -> Result<[u8; 32]> {
    ensure!(
        !key.canonicalize()?.starts_with(archive_root(root)?),
        "keep Inkling recovery key outside the archive"
    );
    let bytes = crate::core::bounded_file::read_bounded_regular_nofollow(key, 32)?
        .context("missing or unstable Inkling recovery key")?;
    let key: [u8; 32] = bytes
        .as_slice()
        .try_into()
        .context("expected a 32-byte recovery key")?;
    ensure!(key != [0; 32], "missing Inkling recovery key");
    Ok(key)
}

/// One decision immediately after an assistant marker. Record the raw
/// winner before processing as well as every surviving first-token score.
#[derive(serde::Serialize)]
struct HeaderChoice {
    offset: usize,
    raw_top: usize,
    allowed: Vec<(usize, f32)>,
}

/// Optional local evidence, including the actual native input and the exact
/// generated prefix (the EOS stop is recorded separately from usage).
#[derive(serde::Serialize)]
struct TokenRecord<'a> {
    id: &'a str,
    stage: &'static str,
    ids: &'a [u32],
    cached: usize,
    terminal: Option<u32>,
    headers: &'a [HeaderChoice],
    recovery: Option<Receipt>,
}

impl TokenRecord<'_> {
    fn record(self, file: &mut Option<File>) -> Result<()> {
        use std::io::Write;
        if let Some(file) = file {
            let mut writer = std::io::BufWriter::new(file);
            serde_json::to_writer(&mut writer, &self)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
        if tracing::enabled!(tracing::Level::DEBUG) {
            // Ordinary diagnostics deliberately exclude the source control's
            // optional numerical header evidence. Borrow IDs, never clone them.
            #[derive(serde::Serialize)]
            struct Record<'a> {
                kind: &'static str,
                id: &'a str,
                stage: &'static str,
                ids: &'a [u32],
                cached: usize,
                terminal: Option<u32>,
                recovery: Option<Receipt>,
            }
            let record = Record {
                kind: "tokens",
                id: self.id,
                stage: self.stage,
                ids: self.ids,
                cached: self.cached,
                terminal: self.terminal,
                recovery: self.recovery,
            };
            tracing::debug!(inkling_record = %serde_json::to_string(&record)?, "Inkling execution");
        }
        Ok(())
    }
}

mod public;
mod schedule;
pub(crate) use public::{generate_public, info_public, serve_public};

fn evidence(path: &std::path::Path) -> Result<File> {
    Ok(File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?)
}

fn serve_once(
    args: &InklingControlArgs,
    worker: &Worker<'_>,
    rt: &Runtime,
    binary: &str,
    revision: u64,
    trace: &mut Option<File>,
    schedule: &mut Option<File>,
) -> Result<bool> {
    check_gate()?;
    let (port, context, slots) = (args.port, args.context as usize, usize::from(args.slots));
    let defaults: Defaults = match &args.profile {
        Some(file) => serde_json::from_reader(File::open(file)?)?,
        None => Defaults::default(),
    };
    defaults.validate()?;
    let config = ServerConfig {
        port,
        queue_capacity: 8,
        request_timeout_seconds: args.request_timeout_seconds,
        gcd: args.gcd,
        gcd_schema_grammar: args
            .gcd_schema
            .as_deref()
            .map(crate::serve::load_experimental_gcd_schema)
            .transpose()?,
        gcd_schema_locked: args.gcd_schema_locked,
        ..Default::default()
    };
    let listener = rt.block_on(tokio::net::TcpListener::bind(("127.0.0.1", port)))?;
    let mut app = AppState::new(config);
    app.engine_config_template.glp_reference = args.glp.clone();
    app.engine_config_template.glp_alpha = args.glp_alpha;
    let archive = archive(args)?;
    let load = || -> Result<_> {
        check_gate()?;
        let policy = app.engine_config_for_path(&args.model)?;
        let mut report = None;
        let (targets, tower) = Target::load_serving(
            worker,
            &args.model,
            context,
            slots,
            app.config.queue_capacity,
            |model| {
                let glp = policy
                    .glp_reference
                    .as_deref()
                    .map(|reference| load_inkling_glp(reference, policy.glp_alpha, model, None))
                    .transpose()?;
                report = glp.as_ref().map(GlpReport::from);
                Ok(glp)
            },
        )?;
        Ok((targets, tower, report))
    };
    let mut placed = (!args.defer_load).then(&load).transpose()?;
    let identity = if let Some((targets, _, _)) = &placed {
        targets[0].identity().to_owned()
    } else {
        // Probe only the bounded declaration; actual activation authenticates
        // all three members and compares the result before publication.
        let bundle = crate::core::split_artifact::resolve_split_bundle(&args.model)?
            .context("expected Inkling descriptor")?;
        ensure!(
            bundle.manifest().profile == crate::core::split_artifact::INKLING_PROFILE,
            "wrong Inkling profile"
        );
        bundle.manifest().text.identity_sha256.clone()
    };
    let gate = Arc::new(activation::Gate::new(identity, args.defer_load, revision));
    if let Some((_, _, report)) = &mut placed {
        gate.publish(report.take());
    }
    let vocab = Arc::new(Vocabulary::new(InklingTokenizer::load(&args.source)?)?);
    let (router, mut jobs) = activate(
        app.clone(),
        context,
        slots,
        archive.is_some(),
        gate.clone(),
        defaults,
        vocab.clone(),
        Target::ARITHMETIC,
        binary.to_owned(),
        RuntimeModel::source(),
    )?;
    let stopping = Arc::new(AtomicBool::new(false));
    let reload = Arc::new(AtomicBool::new(false));
    let stop = stopping.clone();
    let hup = reload.clone();
    let (mut on_hup, mut on_term, mut on_int) = rt.block_on(async {
        std::io::Result::Ok((
            signal(SignalKind::hangup())?,
            signal(SignalKind::terminate())?,
            signal(SignalKind::interrupt())?,
        ))
    })?;
    let mut server = rt.spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = on_hup.recv() => hup.store(true, Relaxed),
                    _ = on_term.recv() => (),
                    _ = on_int.recv() => (),
                }
                stop.store(true, Relaxed);
            })
            .await
    });
    eprintln!(
        "{}",
        json!({"stage":"listening", "port":port, "pid":std::process::id(), "identity":gate.identity, "arithmetic":Target::ARITHMETIC,"source_numeric":false,"qualified":false,"ready":gate.loaded()})
    );
    let (targets, tower) = if let Some((targets, tower, _)) = placed {
        (targets, tower)
    } else {
        // Never retain a queue sender here: idle shutdown must release the
        // receiver even if no client ever requests placement.
        let ended = rt.block_on(async {
            tokio::select! {
                stopped = &mut server => Some(stopped),
                _ = gate.demand.notified() => None,
            }
        });
        if let Some(stopped) = ended {
            stopped??;
            return Ok(reload.load(Relaxed));
        }
        let result = load().and_then(|(targets, tower, report)| {
            ensure!(
                targets[0].identity() == gate.identity,
                "Inkling candidate changed before activation"
            );
            Ok((targets, tower, report))
        });
        match result {
            Ok((targets, tower, report)) => {
                if stopping.load(Relaxed) {
                    drop((tower, targets));
                    let settled = crate::inference::device_settle::take_thread_unsettled()
                        .map_or(Ok(()), |e| {
                            Err(anyhow::anyhow!("Inkling activation teardown failed: {e}"))
                        });
                    return rt.block_on(supervise(jobs, settled, server, &reload));
                }
                gate.publish(report);
                (targets, tower)
            }
            Err(error) => return rt.block_on(supervise(jobs, Err(error), server, &reload)),
        }
    };
    let result = admission::serve(targets, |targets| {
        schedule::run(
            targets, tower, archive, &mut jobs, &vocab, &stopping, trace, schedule,
        )
    })
    .and_then(|()| {
        if let Some(error) = crate::inference::device_settle::take_thread_unsettled() {
            anyhow::bail!("Inkling queue did not settle: {error}");
        }
        Ok(())
    });
    rt.block_on(supervise(jobs, result, server, &reload))
}

// A handler may hold a permit across tokenization. Close admission first,
// then drain even jobs sent on those permits after closure. No queued job
// may reach the retired device. Even HUP requires a new process on failure.
pub(super) async fn supervise<J>(
    mut jobs: mpsc::Receiver<J>,
    worker: Result<()>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
    reload: &AtomicBool,
) -> Result<bool> {
    jobs.close();
    while jobs.recv().await.is_some() {}
    if let Err(error) = &worker {
        eprintln!("Inkling worker failed; restart required: {error:#}");
    }
    let stopped = server.await;
    worker?;
    stopped??;
    Ok(reload.load(Relaxed))
}

pub(crate) fn run(args: &InklingControlArgs) -> Result<()> {
    check_gate()?;
    let mut digest = Sha256::new();
    std::io::copy(&mut File::open(env::current_exe()?)?, &mut digest)?;
    let binary = hex::encode(digest.finalize());
    let rt = Runtime::new()?;
    let mut trace = args.trace.as_deref().map(evidence).transpose()?;
    let mut schedule = args.schedule.as_deref().map(evidence).transpose()?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut revision = 0;
    while serve_once(
        args,
        &worker,
        &rt,
        &binary,
        revision,
        &mut trace,
        &mut schedule,
    )? {
        revision += 2;
    }
    Ok(())
}
