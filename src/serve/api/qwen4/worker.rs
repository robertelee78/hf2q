//! The G2 device, reader, weights and caches never leave their owning thread.
use super::{request, slot::Slot, vision::{Features, Vision}, Decode, GenerationEvent, Graph, Job, Vocabulary};
use crate::{
    core::qwen4_encoding::{Qwen4Tokenizer, Span, VOCAB},
    inference::models::qwen4exp::{cache, files, forward, ple},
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

struct Lane<'d> {
    device: &'d MlxDevice,
    descriptor: &'d files::Descriptor,
    projector: [u8; 32],
    graph: forward::Graph<'d>,
    table: ple::Reader<'d>,
    slot: Slot,
    vision: Vision<'d>,
    features: Features,
    pending: usize,
    shutdown: &'d AtomicBool,
    namespace: [u8; 32],
    tokens: Vec<cache::Token>,
    logits: Vec<f32>,
    fatal: bool,
}

pub(super) fn tokens(dst: &mut Vec<cache::Token>, start: usize, ids: &[u32], spans: &[Span]) {
    dst.clear();
    dst.extend(ids.iter().enumerate().map(|(i, &id)| {
        let absolute = (start + i) as u32;
        cache::Token {
            id,
            absolute,
            rope: Span::rope(spans, start + i),
            segment: 0,
            valid: true,
        }
    }));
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
            descriptor: source.descriptor(),
            projector: runtime.projector,
            graph,
            table,
            slot: Slot::new(
                runtime.context,
                runtime.committed,
                runtime.anchor,
                runtime.archive.as_ref(),
            ),
            vision: Vision::new(source.files().projector()),
            features: Features::default(),
            pending: runtime.pending,
            shutdown,
            namespace: [0; 32],
            tokens: Vec::with_capacity(charge.envelope.tokens),
            logits: Vec::new(),
            fatal: false,
        })
    }

    fn step(
        &mut self,
        ids: &[u32],
        req: &super::Request,
        cancel: &dyn Fn() -> bool,
        emit: bool,
    ) -> Result<()> {
        ensure!(
            !cancel() && !self.shutdown.load(Acquire),
            "cancelled Qwen4 window"
        );
        let cache = self.slot.cache()?;
        let start = cache.progress().target.physical;
        tokens(&mut self.tokens, start, ids, &req.media.spans);
        self.vision
            .gather(&req.media, start..start + ids.len(), &mut self.features)?;
        // A native failure can invalidate device state. Decoder/protocol
        // failures are lane-local and only invalidate the active transaction.
        self.fatal = true;
        let window = forward::Window {
            tokens: &self.tokens,
            media: self.features.window(),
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
        Ok(())
    }
}

impl Graph for Lane<'_> {
    fn prefill(
        &mut self,
        req: &super::Request,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(usize, &mut [f32])> {
        let ids = &req.prompt;
        self.features = Features::default();
        let cached = self.slot.begin(
            self.device,
            self.descriptor,
            self.namespace,
            self.projector,
            req,
        )?;
        let limit = self.table.charge().envelope.tokens;
        let mut cursor = cached;
        while cursor < ids.len() {
            ensure!(!cancel(), "cancelled Qwen4 prefill");
            let count = self.slot.prefill_rows(cursor, ids.len()).min(limit);
            self.slot.checkpoint(ids.len())?;
            self.step(
                &ids[cursor..cursor + count],
                req,
                cancel,
                cursor + 1 == ids.len(),
            )?;
            cursor += count;
        }
        Ok((cached, &mut self.logits))
    }

    fn decode(
        &mut self,
        id: u32,
        req: &super::Request,
        cancel: &dyn Fn() -> bool,
    ) -> Result<&mut [f32]> {
        self.step(&[id], req, cancel, true)?;
        Ok(&mut self.logits)
    }

    fn finish(&mut self, commit: bool) -> Result<()> {
        self.slot.finish(commit && !self.shutdown.load(Acquire))
    }
}

pub(super) fn run(
    runtime: Runtime,
    mut jobs: mpsc::Receiver<Job>,
    ready: SyncSender<u64>,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let device = MlxDevice::new()?;
    let mut lane = Lane::load(&device, &runtime, &shutdown)?;
    if runtime.slots > 1 {
        let result = super::schedule::run(
            &device,
            &runtime,
            &shutdown,
            &mut lane.graph,
            &mut lane.table,
            &mut lane.vision,
            jobs,
            ready,
        );
        runtime.reservation.teardown_marker().begin();
        return result;
    }
    ready.send(runtime.peak).context("Qwen4 launch abandoned")?;
    while let Some(job) = jobs.blocking_recv() {
        lane.namespace = job.namespace;
        if let Err(error) = job.run(&mut lane) {
            tracing::error!(%error, "Qwen4 job failed");
        }
        if shutdown.load(Acquire) {
            break;
        }
        ensure!(!lane.fatal, "Qwen4 native worker failed; reload required");
    }
    runtime.reservation.teardown_marker().begin();
    // Reverse declaration order drops lane and device before the reservation.
    Ok(())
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
        false,
    )
    .map_err(|e| anyhow::anyhow!("invalid Qwen4 generation request: {:?}", e.error))?;
    let device = MlxDevice::new()?;
    let shutdown = AtomicBool::new(false);
    let mut lane = Lane::load(&device, &runtime, &shutdown)?;
    let (_, mut row) = lane.prefill(&req, &|| false)?;
    let mut decoder = Decode::new(req);
    let mut out = std::io::stdout().lock();
    loop {
        let (id, finish) = decoder.step(&vocab, row, |event| {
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
            lane.finish(true)?;
            eprintln!(
                "\nQwen4 completion_tokens={} finish_reason={reason}",
                decoder.generated.len()
            );
            break;
        }
        row = lane.decode(id, &decoder.req, &|| false)?;
    }
    Ok(())
}
