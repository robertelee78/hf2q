//! Ignored, loopback-only graph consumer. The owner binds before loading and
//! runs all Metal operations on this thread. A HUP drains the current queue,
//! drops the bank and re-enters exactly the initial activation path.
use super::*;
use crate::{
    core::inkling_encoding::InklingTokenizer,
    inference::models::inkling2_loop::forward::{Checkpoint, Target, Worker},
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

#[derive(Default)]
struct Retained {
    session: Option<String>,
    ids: Vec<u32>,
    prompt: Option<Prompt>,
}

struct Prompt {
    len: usize,
    key: [u8; 32],
    image: Checkpoint,
}

impl Retained {
    fn matching(&self, session: Option<&str>, prompt: &[u32]) -> usize {
        if session.is_none() || self.session.as_deref() != session {
            return 0;
        }
        // Clients may omit reasoning or reserialize tool arguments. Only the
        // exact prompt boundary is reusable when the live continuation differs.
        [self.ids.len(), self.prompt.as_ref().map_or(0, |p| p.len)]
            .into_iter()
            .find(|&len| len < prompt.len() && prompt.starts_with(&self.ids[..len]))
            .unwrap_or(0)
    }

    fn resume(self, target: &mut Target<'_>, session: Option<&str>, ids: &[u32]) -> Result<usize> {
        let cached = self.matching(session, ids);
        if cached == 0 {
            target.reset()?;
        } else if cached != self.ids.len() {
            let prompt = self.prompt.context("missing Inkling prompt checkpoint")?;
            target.restore(prompt.key, &prompt.image)?;
        }
        ensure!(
            target.position() == cached,
            "retained prefix cursor mismatch"
        );
        Ok(cached)
    }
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
    let vocab = Arc::new(Vocabulary::new(InklingTokenizer::load(&source)?)?);
    let targets = Target::load_lanes(worker, &path, context, slots)?;
    let target = &targets[0];
    let (router, mut jobs) = activate(
        AppState::new(config),
        context,
        slots,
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
    if let Err(error) = schedule::run(targets, &mut jobs, &vocab, &stopping, trace, schedule) {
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

#[test]
fn a_retained_cursor_requires_both_an_explicit_session_and_exact_extension() {
    let retained = Retained {
        session: Some("one".into()),
        ids: vec![5, 6],
        prompt: None,
    };
    assert_eq!(retained.matching(Some("one"), &[5, 6, 7]), 2);
    assert_eq!(retained.matching(Some("two"), &[5, 6, 7]), 0);
    assert_eq!(retained.matching(None, &[5, 6, 7]), 0);
    assert_eq!(retained.matching(Some("one"), &[5, 8, 7]), 0);
    assert_eq!(retained.matching(Some("one"), &[5, 6]), 0);
}
