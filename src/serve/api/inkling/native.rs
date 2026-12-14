//! Ignored, loopback-only graph consumer. The owner binds before loading and
//! runs all Metal operations on this thread. A HUP drains the current queue,
//! drops the bank and re-enters exactly the initial activation path.
use super::*;
use crate::{
    core::inkling_encoding::InklingTokenizer,
    inference::models::inkling2_loop::forward::{
        recovery::{Archive, Receipt, Recovery, Turn},
        Target, Worker,
    },
    serve::api::{sse::StreamStats, state::ServerConfig},
};
use anyhow::Context;
use mlx_native::MlxDevice;
use sha2::{Digest, Sha256};
use std::{env, fs::File, path::PathBuf, sync::atomic::AtomicBool, time::Duration};
use tokio::{
    runtime::Runtime,
    signal::unix::{signal, SignalKind},
};

fn archive() -> Result<Option<Archive>> {
    let config = (
        env::var_os("ADR070_ARCHIVE"),
        env::var_os("ADR070_ARCHIVE_KEY_FILE"),
        environment("ADR070_ARCHIVE_BYTES", 0u64)?,
    );
    let (root, key, budget) = match config {
        (None, None, 0) => return Ok(None),
        (Some(root), Some(key), n) if n > 0 => (PathBuf::from(root), PathBuf::from(key), n),
        _ => anyhow::bail!("provide ADR070_ARCHIVE, ADR070_ARCHIVE_KEY_FILE and positive ADR070_ARCHIVE_BYTES together"),
    };
    ensure!(
        !key.canonicalize()?.starts_with(root.canonicalize()?),
        "keep Inkling recovery key outside the archive"
    );
    let bytes = crate::core::bounded_file::read_bounded_regular_nofollow(&key, 32)?
        .context("missing Inkling recovery key")?;
    let key = bytes
        .as_slice()
        .try_into()
        .context("expected a 32-byte recovery key")?;
    Ok(Some(Archive::open(&root, budget, key)?))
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
        Ok(())
    }
}

mod schedule;

fn environment<T: std::str::FromStr>(key: &str, default: T) -> Result<T> {
    match env::var(key) {
        Ok(value) => value.parse().map_err(|_| anyhow::anyhow!("invalid {key}")),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(e.into()),
    }
}

fn serve_once(
    worker: &Worker<'_>,
    rt: &Runtime,
    binary: &str,
    trace: &mut Option<File>,
    schedule: &mut Option<File>,
) -> Result<bool> {
    check_gate()?;
    let port = environment("ADR070_PORT", 8081u16)?;
    let context = environment("ADR070_CONTEXT", 8192usize)?;
    let slots = environment("ADR070_SLOTS", 1usize)?;
    ensure!(
        port != 0 && (1..=131_072).contains(&context),
        "invalid diagnostic port/context"
    );
    let source = PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let defaults: Defaults = match env::var_os("ADR070_PROFILE") {
        Some(file) => serde_json::from_reader(File::open(file)?)?,
        None => Defaults::default(),
    };
    defaults.validate()?;
    let config = ServerConfig {
        port,
        queue_capacity: 8,
        ..Default::default()
    };
    let listener = rt.block_on(tokio::net::TcpListener::bind(("127.0.0.1", port)))?;
    let archive = archive()?;
    let vocab = Arc::new(Vocabulary::new(InklingTokenizer::load(&source)?)?);
    let targets = Target::load_lanes(worker, &path, context, slots)?;
    let target = &targets[0];
    let (router, mut jobs) = activate(
        AppState::new(config),
        context,
        slots,
        archive.is_some(),
        defaults,
        vocab.clone(),
        target.identity().to_owned(),
        Target::ARITHMETIC,
        binary.to_owned(),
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
    let server = rt.spawn(async move {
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
        json!({"stage":"listening", "port":port, "pid":std::process::id(), "identity":target.identity(), "arithmetic":Target::ARITHMETIC,"source_numeric":false,"qualified":false})
    );
    // A native fault retires the whole worker. Never submit a queued
    // request to a poisoned device, or publish a partial continuation.
    if let Err(error) = schedule::run(
        targets, archive, &mut jobs, &vocab, &stopping, trace, schedule,
    ) {
        jobs.close();
        server.abort();
        return Err(error);
    }
    rt.block_on(server)??;
    if let Some(error) = crate::inference::device_settle::take_thread_unsettled() {
        anyhow::bail!("Inkling queue did not settle: {error}");
    }
    Ok(reload.load(Relaxed))
}

#[test]
#[ignore = "requires exclusive Metal reservation, verified H assets, converted C2 and G2 target"]
fn inkling_openai_control() -> Result<()> {
    check_gate()?;
    let mut digest = Sha256::new();
    std::io::copy(&mut File::open(env::current_exe()?)?, &mut digest)?;
    let binary = hex::encode(digest.finalize());
    let rt = Runtime::new()?;
    let mut trace = env::var_os("ADR070_TRACE")
        .map(File::create_new)
        .transpose()?;
    let mut schedule = env::var_os("ADR070_SCHEDULE")
        .map(File::create_new)
        .transpose()?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    while serve_once(&worker, &rt, &binary, &mut trace, &mut schedule)? {}
    Ok(())
}
