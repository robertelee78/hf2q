//! The device, reader, weights and conversations never leave their owning
//! thread. One graph serves every slot, one window at a time.
use super::{
    request::{self, Media, Request},
    slot::Conversations,
    vision::{Features, Vision},
    Decode, GenerationEvent, Job, Vocabulary,
};
use crate::{
    core::qwen4_encoding::{Qwen4Tokenizer, VOCAB},
    inference::models::qwen4exp::{cache, forward, ple},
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
};
use tokio::sync::mpsc;

pub(super) struct Lane<'d> {
    device: &'d MlxDevice,
    graph: forward::Graph<'d>,
    table: ple::Reader<'d>,
    pub conversations: Conversations,
    vision: Vision<'d>,
    pending: usize,
    shutdown: &'d AtomicBool,
    tokens: Vec<cache::Token>,
    pub logits: Vec<f32>,
    /// A native failure can invalidate device state, so the worker must end.
    /// Every other failure concerns one request only.
    pub fatal: bool,
}

/// Where one request stands in its slot.
pub(super) struct Place {
    pub slot: usize,
    /// Rows found in memory or on disk.
    pub cached: usize,
    /// Rows read so far.
    pub cursor: usize,
    features: Features,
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
        Ok(Self {
            device,
            graph,
            table,
            conversations: Conversations::new(runtime, source.descriptor())?,
            vision: Vision::new(source.files().projector()),
            pending: runtime.pending,
            shutdown,
            tokens: Vec::with_capacity(charge.envelope.tokens),
            logits: Vec::new(),
            fatal: false,
        })
    }

    /// `None` when it is faster to wait for a running request; see `begin`.
    pub(super) fn place(&mut self, req: &Request, want: &[u8]) -> Result<Option<Place>> {
        let found = self.conversations.begin(self.device, req, want)?;
        Ok(found.map(|(slot, cached)| Place {
            slot,
            cached,
            cursor: cached,
            features: Features::default(),
        }))
    }

    /// Read the next window of the prompt, or encode the next frame pair for
    /// it. True when it was the last window and
    /// `logits` holds the row for the first output token.
    pub(super) fn prefill(
        &mut self,
        place: &mut Place,
        req: &Request,
        stop: &dyn Fn() -> bool,
    ) -> Result<bool> {
        let slot = self.conversations.slot(place.slot);
        slot.checkpoint(place.cursor)?;
        let count = slot
            .prefill_rows(place.cursor)
            .min(self.table.charge().envelope.tokens);
        let ids = &req.prompt[place.cursor..place.cursor + count];
        let last = place.cursor + count == req.prompt.len();
        let rows = place.cursor..place.cursor + count;
        if !self.vision.gather(&req.media, rows, &mut place.features, stop)? {
            return Ok(false);
        }
        self.read(place, ids, &req.media, last)?;
        if !last {
            self.conversations.slot(place.slot).grow();
        }
        Ok(last)
    }

    pub(super) fn decode(&mut self, place: &mut Place, id: u32, req: &Request) -> Result<()> {
        // Text only: a picture is always in the prompt.
        place.features = Features::default();
        self.read(place, &[id], &req.media, true)
    }

    fn read(&mut self, place: &mut Place, ids: &[u32], media: &Media, emit: bool) -> Result<()> {
        let cache = self.conversations.slot(place.slot).cache()?;
        let start = place.cursor;
        ensure!(
            cache.progress().target.physical == start,
            "Qwen4 request out of step with its slot"
        );
        media.tokens(start, ids, &mut self.tokens);
        self.fatal = true;
        let window = forward::Window {
            tokens: &self.tokens,
            media: place.features.window(),
            pending_limit: self.pending,
            cancel: self.shutdown,
        };
        if emit {
            let output = self.graph.step(cache, &mut self.table, window)?;
            ensure!(
                output.logits.len() == VOCAB as usize,
                "bad Qwen4 head shape"
            );
            self.logits = output.logits;
        } else {
            self.graph.prefix(cache, &mut self.table, window)?;
        }
        self.fatal = false;
        place.cursor += ids.len();
        Ok(())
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
    runtime.reservation.teardown_marker().begin();
    // Reverse declaration order drops lane and device before the reservation.
    result
}

pub(in crate::serve) fn generate(
    runtime: Runtime,
    tokenizer: Qwen4Tokenizer,
    body: &[u8],
) -> Result<()> {
    let vocab = Vocabulary::new(tokenizer)?;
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
    let device = MlxDevice::new()?;
    let shutdown = AtomicBool::new(false);
    let mut lane = Lane::load(&device, &runtime, &shutdown)?;
    let want = req.media.ledger(&req.prompt);
    let mut place = lane.place(&req, &want)?.context("no Qwen4 slot")?;
    while !lane.prefill(&mut place, &req, &|| false)? {}
    let mut decoder = Decode::new(req);
    let mut out = std::io::stdout().lock();
    loop {
        let (id, finish) = decoder.step(&vocab, &mut lane.logits, |event| {
            if let GenerationEvent::Delta { kind, text } = event {
                match kind {
                    super::DeltaKind::Content => {
                        out.write_all(text.as_bytes())?;
                        out.flush()?;
                    }
                    super::DeltaKind::Reasoning => eprint!("{text}"),
                }
            }
            Ok(())
        })?;
        if let Some(reason) = finish {
            eprintln!(
                "\nQwen4 completion_tokens={} finish_reason={reason}",
                decoder.generated.len()
            );
            break;
        }
        lane.decode(&mut place, id, &decoder.req)?;
    }
    Ok(())
}
