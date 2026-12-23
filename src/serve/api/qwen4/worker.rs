//! The device, reader, weights and conversations never leave their owning
//! thread. One graph serves every slot.
use super::{
    request::{self, Request},
    slot::Conversations,
    vision::{Features, Vision},
    DeltaKind, GenerationEvent, Job, Vocabulary,
};
use crate::{
    core::qwen4_encoding::Qwen4Tokenizer,
    inference::models::qwen4exp::{cache::Token, forward::{self, PROPOSALS}, ple},
    serve::{api::state::ServerConfig, qwen4_admission::Runtime},
};
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use std::{
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering::Acquire},
        mpsc::{channel, RecvTimeoutError, SyncSender},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, Semaphore};

pub(super) struct Lane<'d> {
    pub device: &'d MlxDevice,
    pub graph: forward::Graph<'d>,
    pub table: ple::Reader<'d>,
    pub conversations: Conversations,
    pub vision: Vision<'d>,
    pub pending: usize,
}

/// Where one request stands in its slot.
pub(super) struct Place {
    pub slot: usize,
    /// Rows found in memory or on disk.
    pub cached: usize,
    /// Rows read so far.
    pub cursor: usize,
    /// Its rows in the next window.
    pub tokens: Vec<Token>,
    pub features: Features,
    /// What may come after the last sampled token.
    pub proposals: Vec<u32>,
    /// They are from earlier in the conversation, not from the draft block.
    pub copied: bool,
    /// How far it looks ahead.
    pub depth: usize,
}

impl<'d> Lane<'d> {
    fn load(device: &'d MlxDevice, runtime: &'d Runtime, shutdown: &'d AtomicBool) -> Result<Self> {
        let source = &runtime.source;
        let charge = runtime.ple;
        let table = source
            .table
            .load(charge.placement, charge.envelope, Some(device), shutdown)?;
        ensure!(table.charge() == charge, "Qwen4 reader charge changed");
        let graph = source.load(device, runtime.weights)?;
        ensure!(
            graph.weight_bytes() == runtime.weights,
            "Qwen4 root charge changed"
        );
        ensure!(!shutdown.load(Acquire), "Qwen4 load cancelled");
        let mut lane = Self {
            device,
            graph,
            table,
            conversations: Conversations::new(runtime, source.descriptor())?,
            vision: Vision::new(source.files().projector()),
            pending: runtime.pending,
        };
        lane.warm(runtime.context, shutdown)
            .context("the first Qwen4 windows failed on this GPU")?;
        Ok(lane)
    }

    /// Run every kind of window once: a long one, one with a refused proposal
    /// and a single row. A kernel that does not build stops the start, and the
    /// first request does not wait for the compiler.
    fn warm(&mut self, context: usize, stop: &AtomicBool) -> Result<()> {
        let ahead = PROPOSALS.min(context.saturating_sub(2));
        let most = self.table.charge().envelope.tokens.min(context - ahead - 1);
        let long = most.min(2100);
        let mut cache = self.conversations.blank(self.device, long + 32)?;
        let mut start = 0;
        for (rows, proposed) in [(long, 0), (1 + ahead, ahead), (1, 0)] {
            let tokens: Vec<_> = (start as u32..(start + rows) as u32)
                .map(|at| Token {
                    id: 0,
                    absolute: at,
                    rope: [at; 3],
                    segment: 0,
                    valid: true,
                    media: 0,
                })
                .collect();
            let lane = forward::Lane {
                slot: &mut cache,
                tokens: &tokens,
                media: forward::Media::default(),
                pending_limit: self.pending,
                proposed: Some(proposed),
                draft: 1,
            };
            let kept = self
                .graph
                .step(&mut [lane], &mut self.table, stop, &mut |_, _| Ok(Some((1, Vec::new()))))?;
            start += kept[0].rows;
        }
        Ok(())
    }

    /// `None` when it is faster to wait for a running request; see `begin`.
    pub(super) fn place(&mut self, req: &Request, want: &[u8]) -> Result<Option<Place>> {
        let found = self.conversations.begin(self.device, req, want)?;
        Ok(found.map(|(slot, cached)| Place {
            slot,
            cached,
            cursor: cached,
            tokens: Vec::new(),
            features: Features::default(),
            proposals: Vec::new(),
            copied: false,
            depth: 3,
        }))
    }
}

pub(super) fn run(
    runtime: Runtime,
    jobs: mpsc::Receiver<Job>,
    ready: SyncSender<u64>,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let device = MlxDevice::new()?;
    let mut lane = Lane::load(&device, &runtime, &shutdown)?;
    ready.send(runtime.peak).context("Qwen4 launch abandoned")?;
    let result = super::schedule::run(&mut lane, runtime.slots, jobs, &shutdown);
    let (saved, slow) = channel::<()>();
    if shutdown.load(Acquire) {
        std::thread::spawn(move || {
            if slow.recv_timeout(Duration::from_secs(1)) == Err(RecvTimeoutError::Timeout) {
                eprintln!("saving the last conversation, press Ctrl-C again to quit without it");
            }
        });
    }
    lane.conversations.save(true);
    if let Some(archive) = &runtime.archive {
        archive.flush();
    }
    drop(saved);
    runtime.reservation.teardown_marker().begin();
    // Reverse declaration order drops lane and device before the reservation.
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
        None,
        &Default::default(),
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
        shutdown: shutdown.clone(),
        admitted: Arc::new(Arc::new(Semaphore::new(1)).try_acquire_owned()?),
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
