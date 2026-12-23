//! A request owns one decoder, output reservation and clock across every
//! scheduling cut. Never reconstruct grammar, penalties or RNG on resume.
use super::*;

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
    _admitted: request::Admitted,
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
        ensure!(!self.cancelled(), "cancelled Qwen4 generation");
        let decode = *self.decode.get_or_insert_with(Instant::now);
        // DBG
        if std::env::var_os("Q4TOP").is_some() {
            let top = row.iter().copied().fold(f32::MIN, f32::max);
            let sum: f64 = row.iter().map(|v| ((v - top) as f64).exp()).sum();
            let mut ids: Vec<usize> = (0..row.len()).collect();
            ids.select_nth_unstable_by(4, |a, b| row[*b].total_cmp(&row[*a]));
            ids.truncate(5);
            ids.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
            let list: Vec<_> = ids.iter().map(|&i| format!("{i}:{:.4}", (row[i] - top) as f64 - sum.ln())).collect();
            eprintln!("TOP {} {}", self.decoder.generated.len(), list.join(" "));
        }
        let (id, finish) = self.decoder.step(&self.vocab, row, |event| {
            self.first
                .get_or_insert_with(|| self.start.elapsed().as_secs_f64() * 1000.0);
            self.tx
                .try_send(event)
                .map_err(|_| anyhow::anyhow!("Qwen4 output backpressure"))
        })?;
        ensure!(!self.cancelled(), "cancelled Qwen4 output");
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
