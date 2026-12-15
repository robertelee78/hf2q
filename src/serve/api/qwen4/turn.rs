//! A request owns one decoder, output reservation and clock across every
//! scheduling cut. Never reconstruct grammar, penalties or RNG on resume.
use super::*;
use crate::inference::models::qwen4exp::forward::measure;
use anyhow::Context;

pub(super) struct Turn {
    pub id: String,
    pub cached: usize,
    pub decoder: Decode,
    vocab: Arc<Vocabulary>,
    tx: mpsc::Sender<GenerationEvent>,
    terminal: mpsc::OwnedPermit<GenerationEvent>,
    metrics: Arc<ServerMetrics>,
    start: Instant,
    timeout: u64,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    prefill: Instant,
    decode: Option<Instant>,
    first: Option<f64>,
}

impl Job {
    pub(super) fn begin(self) -> Result<Turn> {
        // Reserve the terminal before starting any graph work. No blocking
        // send is allowed on this device thread, including after an error.
        let terminal = self
            .tx
            .clone()
            .try_reserve_owned()
            .map_err(|_| anyhow::anyhow!("closed Qwen4 output before admission"))?;
        Ok(Turn {
            id: self.id,
            cached: 0,
            decoder: Decode::new(self.req),
            vocab: self.vocab,
            tx: self.tx,
            terminal,
            metrics: self.metrics,
            start: self.start,
            timeout: self.timeout,
            shutdown: self.shutdown,
            prefill: Instant::now(),
            decode: None,
            first: None,
        })
    }

    pub(crate) fn run(self, graph: &mut impl Graph) -> Result<()> {
        let mut turn = self.begin()?;
        if turn.cancelled() {
            turn.end(None);
            return Ok(());
        }
        let choice = measure::Choice::start(&turn.id);
        let trial = measure::Session::begin(&turn.id);
        let result = (|| {
            let (cached, mut row) =
                graph.prefill(&turn.decoder.req.prompt, &|| turn.cancelled())?;
            ensure!(
                cached < turn.decoder.req.prompt.len(),
                "invalid cached Qwen4 prefix"
            );
            turn.cached = cached;
            loop {
                measure::decision(row);
                measure::mark("sample", 0);
                if let Some(done) = turn.consume(row)? {
                    return Ok::<_, anyhow::Error>(done);
                }
                let id = *turn
                    .decoder
                    .generated
                    .last()
                    .context("missing Qwen4 token")?;
                measure::mark("decode", 0);
                row = graph.decode(id, &|| turn.cancelled())?;
            }
        })();
        let commit = result.is_ok() && !turn.cancelled();
        measure::mark("finish", 0);
        graph.finish(commit)?;
        let traced = trial.is_some();
        if let Some(t) = trial {
            t.finish(
                &turn.decoder.req.prompt,
                turn.cached,
                &turn.decoder.generated,
                commit,
            )?;
        }
        if let Some(arm) = choice {
            arm.finish(commit, traced)?;
        }
        match result {
            Ok(event) => {
                turn.end(commit.then_some(event));
                Ok(())
            }
            Err(error) => {
                let cancelled = turn.cancelled();
                turn.end(None);
                if cancelled {
                    Ok(())
                } else {
                    Err(error)
                }
            }
        }
    }
}

impl Turn {
    pub fn cancelled(&self) -> bool {
        self.tx.is_closed()
            || self.shutdown.load(std::sync::atomic::Ordering::Acquire)
            || self.timeout != 0 && self.start.elapsed().as_secs() >= self.timeout
    }

    pub fn consume(&mut self, row: &mut [f32]) -> Result<Option<GenerationEvent>> {
        ensure!(!self.cancelled(), "cancelled Qwen4 generation");
        let decode = *self.decode.get_or_insert_with(Instant::now);
        let (_, finish) = self.decoder.step(&self.vocab, row, |event| {
            self.first
                .get_or_insert_with(|| self.start.elapsed().as_secs_f64() * 1000.0);
            self.tx
                .try_send(event)
                .map_err(|_| anyhow::anyhow!("Qwen4 output backpressure"))
        })?;
        ensure!(!self.cancelled(), "cancelled Qwen4 output");
        Ok(finish.map(|finish_reason| GenerationEvent::Done {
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
        }))
    }

    pub fn end(self, done: Option<GenerationEvent>) {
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
