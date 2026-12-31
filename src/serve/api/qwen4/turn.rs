//! A request owns one decoder, output reservation and clock across every
//! scheduling cut. Never reconstruct grammar, penalties or RNG on resume.
use super::{echo::Echo, *};
use crate::inference::models::qwen4exp::forward::PROPOSALS;

/// Windows with proposals of one kind, and what became of them.
#[derive(Default)]
struct Tally {
    windows: usize,
    proposed: usize,
    accepted: usize,
    none: usize,
    all: usize,
    /// Tokens of the model itself: in place of a refused proposal, or after
    /// the last accepted one.
    replaced: usize,
    bonus: usize,
}

impl std::fmt::Display for Tally {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { windows, proposed, accepted, none, all, replaced, bonus } = self;
        write!(f, "{accepted} of {proposed} accepted in {windows} windows ({none} none, {all} all)")?;
        write!(f, ", {replaced} replaced, {bonus} bonus")
    }
}

pub(super) struct Turn {
    pub id: String,
    pub cached: usize,
    pub decoder: Decode,
    echo: Echo,
    vocab: Arc<Vocabulary>,
    tx: mpsc::Sender<GenerationEvent>,
    terminal: mpsc::OwnedPermit<GenerationEvent>,
    metrics: Arc<ServerMetrics>,
    pub ui: RequestActivity,
    start: Instant,
    timeout: u64,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    prefill: Instant,
    decode: Option<Instant>,
    first: Option<f64>,
    drafted: Tally,
    copied: Tally,
    /// Tokens of windows without a proposal.
    single: usize,
    /// The proposals of the running window, whether they are copies, and how
    /// many tokens it gave so far.
    checks: (Vec<u32>, bool, usize),
    _admitted: request::Admitted,
}

impl Job {
    pub(super) fn begin(self) -> Result<Turn> {
        // Reserve the terminal before starting any graph work. No blocking
        // send is allowed on this device thread, including after an error.
        let Ok(terminal) = self.tx.clone().try_reserve_owned() else {
            self.ui.finish("cancelled");
            anyhow::bail!("closed Qwen4 output before admission");
        };
        Ok(Turn {
            id: self.id,
            cached: 0,
            echo: Echo::new(&self.req.prompt),
            decoder: Decode::new(self.req),
            vocab: self.vocab,
            tx: self.tx,
            terminal,
            metrics: self.metrics,
            ui: self.ui,
            start: self.start,
            timeout: self.timeout,
            shutdown: self.shutdown,
            prefill: Instant::now(),
            decode: None,
            first: None,
            drafted: Tally::default(),
            copied: Tally::default(),
            single: 0,
            checks: Default::default(),
            _admitted: self.admitted,
        })
    }
}

impl Turn {
    pub fn cancelled(&self) -> bool {
        self.tx.is_closed()
            || self.shutdown.load(std::sync::atomic::Ordering::Acquire)
            || self.timeout != 0 && self.start.elapsed().as_secs() >= self.timeout
    }

    pub fn consume(&mut self, row: &mut [f32]) -> Result<(u32, Option<GenerationEvent>)> {
        let (proposals, copied, seen) = &self.checks;
        if *seen == 0 && !proposals.is_empty() {
            let tally = if *copied { &mut self.copied } else { &mut self.drafted };
            tally.windows += 1;
            tally.proposed += proposals.len();
        }
        ensure!(!self.cancelled(), "cancelled Qwen4 generation");
        let decode = *self.decode.get_or_insert_with(Instant::now);
        let (id, finish) = self.decoder.step(&self.vocab, row, |event| {
            self.first
                .get_or_insert_with(|| self.start.elapsed().as_secs_f64() * 1000.0);
            self.tx
                .try_send(event)
                .map_err(|_| anyhow::anyhow!("Qwen4 output backpressure"))
        })?;
        self.count(id);
        ensure!(!self.cancelled(), "cancelled Qwen4 output");
        self.echo.push(id);
        let done = finish.map(|finish_reason| GenerationEvent::Done {
            finish_reason,
            prompt_tokens: self.decoder.req.prompt.len(),
            completion_tokens: self.decoder.generated.len(),
            stats: StreamStats {
                cached_prompt_tokens: Some(self.cached),
                reasoning_tokens: Some(self.decoder.reasoning),
                time_to_first_token_ms: self.first,
                prefill_time_secs: Some((decode - self.prefill).as_secs_f64()),
                decode_time_secs: Some(decode.elapsed().as_secs_f64()),
                total_time_secs: Some(self.start.elapsed().as_secs_f64()),
                ..Default::default()
            },
        });
        Ok((id, done))
    }

    /// After a window: how far the prompt or the answer is.
    pub fn show(&self, cursor: usize) {
        match self.decode {
            Some(decode) => self.ui.decode(
                self.decoder.generated.len(),
                self.decoder.req.sampling.max_tokens,
                decode.elapsed(),
            ),
            None => self.ui.prefill(cursor),
        }
    }

    /// Tokens that this answer may still have.
    pub fn left(&self) -> usize {
        self.decoder.req.sampling.max_tokens.saturating_sub(self.decoder.generated.len())
    }

    /// What came after the last tokens when they were written before.
    pub fn follow(&self) -> Vec<u32> {
        self.echo.next(PROPOSALS)
    }

    /// The next tokens come from a window that checks `proposals`.
    pub fn window(&mut self, copied: bool, proposals: &[u32]) {
        self.checks = (proposals.to_vec(), copied, 0);
    }

    /// Where a token came from. The end token counts as well.
    fn count(&mut self, id: u32) {
        let (proposals, copied, seen) = &mut self.checks;
        if proposals.is_empty() {
            self.single += 1;
            return;
        }
        let tally = if *copied { &mut self.copied } else { &mut self.drafted };
        match proposals.get(*seen) {
            Some(&p) if p == id => {
                tally.accepted += 1;
                tally.all += usize::from(*seen + 1 == proposals.len());
            }
            Some(_) => {
                tally.replaced += 1;
                tally.none += usize::from(*seen == 0);
            }
            None => tally.bonus += 1,
        }
        *seen += 1;
    }

    pub fn end(mut self, done: Option<GenerationEvent>) {
        self.ui.finish(match &done {
            _ if self.tx.is_closed() => "cancelled",
            Some(GenerationEvent::Done { .. }) => "complete",
            None if self.cancelled() => "cancelled",
            _ => "failed",
        });
        // Before the client can send the next request.
        let req = &mut self.decoder.req;
        let from = req.prompt.len();
        req.prompt.extend_from_slice(&self.decoder.generated);
        let mut rows = Vec::new();
        req.media.tokens(0, &req.prompt, &mut rows);
        self.vocab.learn(&rows, from);
        if let Some(decode) = self.decode {
            // What a client that left has received is not known.
            let delivered = match done {
                Some(_) if !self.tx.is_closed() => format!("{} delivered", self.decoder.delivered(&self.vocab)),
                _ => "not finished".into(),
            };
            tracing::info!(
                "Qwen4 answer: {} tokens in {:.2} s, {delivered}; drafted: {}; copied: {}; {} without a proposal",
                self.decoder.generated.len(),
                decode.elapsed().as_secs_f64(),
                self.drafted,
                self.copied,
                self.single,
            );
        }
        if self.tx.is_closed() {
            if self.decoder.req.stream {
                self.metrics.sse_cancellations.fetch_add(1, Relaxed);
            }
        } else {
            self.terminal.send(
                done.unwrap_or_else(|| GenerationEvent::Error("Qwen4 generation failed".into())),
            );
        }
    }
}
