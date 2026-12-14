//! Ignored, loopback-only graph consumer. The owner binds before loading and
//! runs all Metal operations on this thread. A HUP drains the current queue,
//! drops the bank and re-enters exactly the initial activation path.
use super::*;
use crate::{
    core::inkling_encoding::InklingTokenizer,
    inference::models::inkling2_loop::forward::{
        recovery::{Archive, Receipt, Recovery},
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
    recovery: Receipt,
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

fn run_job(
    mut job: Job,
    target: &mut Target<'_>,
    retained: &mut Recovery,
    vocab: &Vocabulary,
    rt: &Runtime,
    stopping: &AtomicBool,
    trace: &mut Option<File>,
) -> Result<()> {
    let tx = &job.tx;
    let cancelled = || tx.is_closed() || stopping.load(Relaxed);
    if cancelled() {
        return Ok(());
    }
    let mut turn = retained.resume(target, job.session.as_deref(), &job.req.prompt)?;
    let cached = turn.cached();
    TokenRecord {
        id: &job.id,
        stage: "prompt",
        ids: &job.req.prompt,
        cached,
        terminal: None,
        headers: &[],
        recovery: turn.receipt(),
    }
    .record(trace)?;
    let prefill = Instant::now();
    let prompt_tokens = job.req.prompt.len();
    let mut last = None;
    for chunk in job.req.prompt[cached..].chunks(16) {
        if cancelled() {
            return Ok(());
        }
        last = Some(turn.prefill(chunk)?);
    }
    let mut row = last.context("empty Inkling suffix")?;
    turn.retain(&job.req.prompt)?;
    let decode = Instant::now();
    let mut first = None;
    let mut decoder = decode::Decode::new(&job.req, vocab);
    let mut headers = Vec::new();
    let send = |event| {
        rt.block_on(async {
            tx.send_timeout(event, Duration::from_secs(30))
                .await
                .map_err(|_| anyhow::anyhow!("client disconnected or stalled"))
        })
    };
    loop {
        if cancelled() {
            return Ok(());
        }
        let header = (trace.is_some()
            && decoder.generated.last() == Some(&crate::core::inkling_encoding::ASSISTANT))
        .then(|| (decoder.generated.len(), row.greedy()));
        let step = decoder.step(&mut job.req, &mut row.logits, |event| {
            first.get_or_insert_with(|| job.start.elapsed().as_secs_f64() * 1000.);
            send(event)
        });
        let (next, finish) = match step {
            Ok(result) => result,
            Err(error) => {
                eprintln!("Inkling generation failed: {error:#}");
                let _ = send(GenerationEvent::Error(
                    "invalid Inkling generation or stalled receiver".into(),
                ));
                return Ok(());
            }
        };
        if let Some((offset, raw_top)) = header {
            headers.push(HeaderChoice {
                offset,
                raw_top,
                allowed: row
                    .logits
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, score)| score.is_finite())
                    .collect(),
            });
        }
        if let Some(finish_reason) = finish {
            TokenRecord {
                id: &job.id,
                stage: finish_reason,
                ids: &decoder.generated,
                cached,
                terminal: Some(next),
                headers: &headers,
                recovery: turn.receipt(),
            }
            .record(trace)?;
            let stats = StreamStats {
                cached_prompt_tokens: Some(cached),
                reasoning_tokens: Some(decoder.reasoning),
                time_to_first_token_ms: first,
                prefill_time_secs: Some((decode - prefill).as_secs_f64()),
                decode_time_secs: Some(decode.elapsed().as_secs_f64()),
                total_time_secs: Some(job.start.elapsed().as_secs_f64()),
                ..Default::default()
            };
            let done = GenerationEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens: decoder.generated.len(),
                stats,
            };
            if send(done).is_ok() && finish_reason != "length" {
                let commit = turn.finish(&decoder.generated)?;
                if trace.is_some() {
                    eprintln!(
                        "{}",
                        json!({"stage":"committed","id":job.id,"recovery":commit})
                    );
                }
            }
            return Ok(());
        }
        if cancelled() {
            return Ok(());
        }
        row = turn.token(next)?;
    }
}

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
) -> Result<bool> {
    check_gate()?;
    let port = environment("ADR070_PORT", 8081u16)?;
    let context = environment("ADR070_CONTEXT", 8192usize)?;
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
    let mut target = Target::load(worker, &path, context)?;
    let mut retained = Recovery::new(&target)?;
    let persistent = archive.is_some();
    if let Some(archive) = archive {
        retained.attach(archive);
    }
    let (router, mut jobs) = activate(
        AppState::new(config),
        context,
        defaults,
        vocab.clone(),
        target.identity().to_owned(),
        Target::ARITHMETIC,
        binary.to_owned(),
        persistent,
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
    while let Some(job) = jobs.blocking_recv() {
        // A native fault retires the whole worker. Never reset after a failed
        // forward or submit a queued request to a poisoned device.
        if let Err(error) = run_job(
            job,
            &mut target,
            &mut retained,
            &vocab,
            rt,
            &stopping,
            trace,
        ) {
            jobs.close();
            server.abort();
            return Err(error);
        }
    }
    rt.block_on(server)??;
    retained.spill(&target)?;
    drop(retained);
    drop(target);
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
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    while serve_once(&worker, &rt, &binary, &mut trace)? {}
    Ok(())
}
