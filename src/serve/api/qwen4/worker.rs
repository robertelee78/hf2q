//! The G2 device, reader, weights and caches never leave their owning thread.
use super::{request, vision::Vision, DeltaKind, GenerationEvent, Job, Vocabulary};
use crate::{
    core::qwen4_encoding::Qwen4Tokenizer,
    serve::{api::state::ServerConfig, qwen4_admission::Runtime},
};
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use std::{
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering::Acquire},
        mpsc::SyncSender,
        Arc,
    },
    time::Instant,
};
use tokio::sync::mpsc;

pub(super) fn run(
    runtime: Runtime,
    jobs: mpsc::Receiver<Job>,
    ready: SyncSender<u64>,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let device = MlxDevice::new()?;
    let (source, charge) = (&runtime.source, runtime.ple);
    let mut table =
        source
            .table
            .load(charge.placement, charge.envelope, Some(&device), &shutdown)?;
    ensure!(table.charge() == charge, "Qwen4 reader charge changed");
    let mut graph = source.load(&device, runtime.weights)?;
    ensure!(
        graph.weight_bytes() == runtime.weights,
        "Qwen4 root charge changed"
    );
    ensure!(!shutdown.load(Acquire), "Qwen4 load cancelled");
    let mut vision = Vision::new(source.files().projector());
    let result = super::schedule::run(
        &device,
        &runtime,
        &shutdown,
        &mut graph,
        &mut table,
        &mut vision,
        jobs,
        ready,
    );
    // The locals drop before the reservation does.
    runtime.reservation.teardown_marker().begin();
    result
}

/// One request through the same worker that serves clients.
pub(in crate::serve) fn generate(
    runtime: Runtime,
    tokenizer: Qwen4Tokenizer,
    body: &[u8],
) -> Result<()> {
    let vocab = Arc::new(Vocabulary::new(tokenizer)?);
    let req = request::prepare(
        body,
        "qwen4exp",
        runtime.context,
        &ServerConfig::default(),
        &vocab,
        false,
    )
    .map_err(|e| anyhow::anyhow!("invalid Qwen4 generation request: {:?}", e.error))?;
    let shutdown = Arc::new(AtomicBool::new(false));
    // Printing never holds up the worker.
    let (tx, mut events) = mpsc::channel(2 * req.sampling.max_tokens + 16);
    let (queue, jobs) = mpsc::channel(1);
    let job = Job {
        id: "generate".into(),
        req,
        vocab,
        tx,
        metrics: Default::default(),
        start: Instant::now(),
        timeout: 0,
        namespace: [0; 32],
        shutdown: shutdown.clone(),
    };
    queue.try_send(job).ok().context("Qwen4 queue")?;
    drop(queue);
    let (ready, _loaded) = std::sync::mpsc::sync_channel(1);
    let printer = std::thread::spawn(move || print(&mut events));
    run(runtime, jobs, ready, shutdown)?;
    let finished = printer.join();
    ensure!(
        finished.map_err(|_| anyhow::anyhow!("Qwen4 output failed"))??,
        "Qwen4 generation failed"
    );
    Ok(())
}

/// Answer to stdout, reasoning and speeds to stderr.
fn print(events: &mut mpsc::Receiver<GenerationEvent>) -> Result<bool> {
    let mut out = std::io::stdout().lock();
    let mut finished = false;
    while let Some(event) = events.blocking_recv() {
        match event {
            GenerationEvent::Delta { kind, text } => match kind {
                DeltaKind::Content => {
                    out.write_all(text.as_bytes())?;
                    out.flush()?;
                }
                DeltaKind::Reasoning => eprint!("{text}"),
            },
            GenerationEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                stats,
            } => {
                let speed = |n: usize, secs: Option<f64>| {
                    secs.map_or(0.0, |s| n as f64 / s.max(1e-9))
                };
                eprintln!(
                    "\nPrompt: {prompt_tokens} tokens, {:.0} tok/s. Output: {completion_tokens} tokens, {:.1} tok/s. Finish: {finish_reason}",
                    speed(prompt_tokens, stats.prefill_time_secs),
                    speed(completion_tokens, stats.decode_time_secs),
                );
                finished = true;
            }
            _ => (),
        }
    }
    Ok(finished)
}
