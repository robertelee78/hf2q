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

fn run_job(
    mut job: Job,
    target: &mut Target<'_>,
    retained: &mut Retained,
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
    // Consume the previous image before reserving the next. Cancellation or
    // failure never leaves a partial continuation available to a retry.
    let cached =
        std::mem::take(retained).resume(target, job.session.as_deref(), &job.req.prompt)?;
    TokenRecord {
        id: &job.id,
        stage: "prompt",
        ids: &job.req.prompt,
        cached,
        terminal: None,
        headers: &[],
    }
    .record(trace)?;
    let prefill = Instant::now();
    let prompt_tokens = job.req.prompt.len();
    let mut last = None;
    for chunk in job.req.prompt[cached..].chunks(16) {
        if cancelled() {
            return Ok(());
        }
        last = Some(target.prefill(chunk)?);
    }
    let mut row = last.context("empty Inkling suffix")?;
    let prompt = if job.session.is_some() {
        Some(Prompt {
            len: prompt_tokens,
            key: target.prefix_key(),
            image: target.checkpoint(usize::MAX)?,
        })
    } else {
        None
    };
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
            if send(done).is_ok() && job.session.is_some() && finish_reason != "length" {
                // Exclude a sampled terminal that was not fed back. Never
                // approximate a re-rendered prefix (e.g. argument key order).
                let processed = target
                    .position()
                    .checked_sub(prompt_tokens)
                    .context("invalid target cursor")?;
                let processed = decoder
                    .generated
                    .get(..processed)
                    .context("invalid generated cursor")?;
                retained.ids = job.req.prompt;
                retained.ids.extend_from_slice(processed);
                retained.prompt = prompt;
                retained.session = job.session;
            }
            return Ok(());
        }
        if cancelled() {
            return Ok(());
        }
        row = target.token(next)?;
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
    let vocab = Arc::new(Vocabulary::new(InklingTokenizer::load(&source)?)?);
    let mut target = Target::load(worker, &path, context)?;
    let (router, mut jobs) = activate(
        AppState::new(config),
        context,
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
    let mut retained = Retained::default();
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
