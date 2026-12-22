//! Foreground serve dashboard and tracing handoff.
//!
//! Lifecycle snapshots are authoritative; the bounded channel only wakes the
//! renderer. No lifecycle lock is held during terminal I/O, and producers
//! never wait for channel space or for the terminal.

use std::collections::{BTreeMap, VecDeque};
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tracing_subscriber::fmt::MakeWriter;

use crate::cli::OperatorUiArg;

mod render;
use render::{draw, enter_terminal, restore_terminal};

const EVENT_CAPACITY: usize = 256;
const STARTUP_LOG_CAPACITY: usize = 256;
const STARTUP_LOG_LINE_BYTES: usize = 8192;
const REDRAW_INTERVAL: Duration = Duration::from_millis(200);
const FINISHED_RETENTION: Duration = Duration::from_secs(4);
const FINISHED_CAPACITY: usize = 32;
const MAX_LOG_LINES: usize = 4;
const STRUCTURED_PROGRESS_MESSAGES: &[&str] = &[
    "chat completion request received",
    "chat completion prepared; dispatching",
    "streaming request submitted",
    "streaming request enqueued",
    "bounded prefill chunk complete",
    "request started",
    "prefill planned",
    "prefill progress",
    "decode started",
    "decode progress",
];

static EVENT_SINK: Mutex<Option<Arc<EventPublisher>>> = Mutex::new(None);
static EVENT_SINK_STOPPING: AtomicBool = AtomicBool::new(false);
static STARTUP_LOG_SINK: Mutex<Option<StartupLogBuffer>> = Mutex::new(None);
/// Sticky engine-failure reason. Dashboard events are best-effort
/// `try_send`, so a full queue could drop the one event that matters; the
/// render loop also polls this slot so the failure is always shown.
static ENGINE_FAILURE: Mutex<Option<String>> = Mutex::new(None);

struct StartupLogBuffer {
    lines: VecDeque<String>,
    dropped: usize,
}

/// Keeps tracing from painting through the direct-serve startup progress row.
/// The bounded buffer is flushed after the row is cleared, or on early-error
/// drop, so verbose diagnostics remain available without corrupting the TUI.
pub(crate) struct StartupLogGuard {
    active: bool,
}

pub(crate) fn begin_startup_log_capture() -> StartupLogGuard {
    let active = STARTUP_LOG_SINK.lock().is_ok_and(|mut sink| {
        if sink.is_some() {
            false
        } else {
            *sink = Some(StartupLogBuffer {
                lines: VecDeque::with_capacity(STARTUP_LOG_CAPACITY),
                dropped: 0,
            });
            true
        }
    });
    StartupLogGuard { active }
}

impl StartupLogGuard {
    pub(crate) fn finish(&mut self) -> io::Result<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        flush_startup_logs()
    }
}

impl Drop for StartupLogGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = flush_startup_logs();
        }
    }
}

fn flush_startup_logs() -> io::Result<()> {
    let buffer = STARTUP_LOG_SINK
        .lock()
        .ok()
        .and_then(|mut sink| sink.take());
    let Some(buffer) = buffer else {
        return Ok(());
    };
    let mut stderr = io::stderr().lock();
    for line in buffer.lines {
        stderr.write_all(line.as_bytes())?;
        if !line.ends_with('\n') {
            stderr.write_all(b"\n")?;
        }
    }
    if buffer.dropped > 0 {
        writeln!(
            stderr,
            "hf2q: {count} verbose startup log lines were omitted from the bounded TUI buffer",
            count = buffer.dropped
        )?;
    }
    stderr.flush()
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct RequestKey {
    family: &'static str,
    id: u64,
}

#[derive(Debug)]
enum Event {
    Started {
        key: RequestKey,
        slot: Option<u32>,
        mode: &'static str,
        prompt_tokens: usize,
        max_tokens: usize,
    },
    PrefillPlanned {
        key: RequestKey,
        cached_tokens: usize,
        work_tokens: usize,
    },
    PrefillProgress {
        key: RequestKey,
        processed_tokens: usize,
        work_tokens: usize,
        tokens_per_second: f64,
    },
    DecodeProgress {
        key: RequestKey,
        generated_tokens: usize,
        max_tokens: usize,
        tokens_per_second: f64,
        thinking_tokens: Option<usize>,
        thinking_budget: Option<usize>,
        thinking_forced_closed: bool,
        answer_event_delivered: bool,
    },
    Finished {
        key: RequestKey,
        outcome: &'static str,
    },
    SlotAssigned {
        key: RequestKey,
        slot: u32,
    },
    Wake,
    Unhealthy(String),
    HttpReady,
    Log(String),
    Stop,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Queued,
    Prefill,
    Decode,
    Complete,
    Cancelled,
    Failed,
}

#[derive(Clone)]
struct RequestView {
    key: RequestKey,
    slot: Option<u32>,
    mode: &'static str,
    phase: Phase,
    prompt_tokens: usize,
    max_tokens: usize,
    cached_tokens: usize,
    completed_tokens: usize,
    work_tokens: usize,
    generated_tokens: usize,
    thinking_tokens: Option<usize>,
    thinking_budget: Option<usize>,
    thinking_forced_closed: bool,
    answer_event_delivered: bool,
    rate: f64,
    started: Instant,
    finished_at: Option<Instant>,
}

#[derive(Clone, Copy, Default)]
struct LifecycleTotals {
    admitted: u64,
    complete: u64,
    cancelled: u64,
    failed: u64,
}

/// V4.1's request-local guards bound active entries by admitted physical slots
/// plus the request undergoing admission (one for serial execution). Legacy
/// producers retain responsibility for pairing admission with finalization.
/// Terminal detail is bounded; totals retain every transition even if the
/// terminal is stalled for many requests.
#[derive(Clone, Default)]
struct LifecycleState {
    requests: BTreeMap<RequestKey, RequestView>,
    finished: VecDeque<RequestKey>,
    totals: LifecycleTotals,
    http_ready: bool,
}

impl LifecycleState {
    fn finish(&mut self, key: RequestKey, outcome: &'static str) {
        let Some(request) = self.requests.get_mut(&key) else {
            return;
        };
        if request.finished_at.is_some() {
            return;
        }
        request.phase = match outcome {
            "cancelled" => {
                self.totals.cancelled += 1;
                Phase::Cancelled
            }
            "failed" => {
                self.totals.failed += 1;
                Phase::Failed
            }
            _ => {
                self.totals.complete += 1;
                Phase::Complete
            }
        };
        request.finished_at = Some(Instant::now());
        self.finished.push_back(key);
        if self.finished.len() > FINISHED_CAPACITY {
            if let Some(oldest) = self.finished.pop_front() {
                self.requests.remove(&oldest);
            }
        }
    }

    fn fail_active(&mut self) {
        // Finish removes only terminal entries, so collect the bounded active
        // set before updating the recent-history ring.
        let active: Vec<_> = self.requests.values()
            .filter(|request| request.finished_at.is_none())
            .map(|request| request.key)
            .collect();
        for key in active {
            self.finish(key, "failed");
        }
    }
}

struct EventPublisher {
    sender: SyncSender<Event>,
    lifecycle: Mutex<LifecycleState>,
}

impl EventPublisher {
    fn publish(&self, event: Event) -> bool {
        enqueue(&self.sender, event, &self.lifecycle)
    }
}

/// A request keeps its own publisher rather than consulting mutable global
/// routing on every token. It cannot finish a different dashboard session.
pub(crate) struct RequestLifecycle {
    key: RequestKey,
    publisher: Arc<EventPublisher>,
}

impl RequestLifecycle {
    pub(crate) fn assign_slot(&self, slot: u32) {
        self.publisher.publish(Event::SlotAssigned { key: self.key, slot });
    }

    pub(crate) fn plan(&self, cached_tokens: usize, work_tokens: usize) {
        self.publisher.publish(Event::PrefillPlanned {
            key: self.key, cached_tokens, work_tokens,
        });
    }

    pub(crate) fn prefill(&self, processed_tokens: usize, work_tokens: usize, tokens_per_second: f64) {
        self.publisher.publish(Event::PrefillProgress {
            key: self.key, processed_tokens, work_tokens, tokens_per_second,
        });
    }

    pub(crate) fn decode(&self, generated_tokens: usize, max_tokens: usize, tokens_per_second: f64) {
        self.publisher.publish(Event::DecodeProgress {
            key: self.key, generated_tokens, max_tokens, tokens_per_second,
            thinking_tokens: None, thinking_budget: None,
            thinking_forced_closed: false, answer_event_delivered: false,
        });
    }

    pub(crate) fn finish(&self, outcome: &'static str) {
        self.publisher.publish(Event::Finished { key: self.key, outcome });
    }
}

struct DashboardState {
    model: String,
    family: String,
    endpoint: String,
    max_slots: u32,
    started: Instant,
    lifecycle: LifecycleState,
    logs: VecDeque<String>,
    unhealthy: Option<String>,
    http_ready: bool,
}

pub(crate) struct OperatorUiGuard {
    sender: Option<SyncSender<Event>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for OperatorUiGuard {
    fn drop(&mut self) {
        // Keep presentation ownership until the renderer has restored the
        // terminal. Teardown-time logs are deliberately discarded instead of
        // painting through an alternate screen that is still active.
        EVENT_SINK_STOPPING.store(true, Ordering::Release);
        if let Some(sender) = self.sender.take() {
            // Best-effort wakeup; the stopping flag is authoritative when a
            // saturated presentation queue cannot accept the control event.
            let _ = sender.try_send(Event::Stop);
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Ok(mut sink) = EVENT_SINK.lock() {
            *sink = None;
        }
        EVENT_SINK_STOPPING.store(false, Ordering::Release);
    }
}

/// Restores the caller's terminal exactly once even if the renderer unwinds.
struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

/// A per-tracing-event buffer. Before the dashboard starts it preserves the
/// normal stderr stream; while active it forwards whole lines to the bounded
/// dashboard channel instead of painting through the live screen.
pub(crate) struct LogLineWriter {
    bytes: Vec<u8>,
    truncated: bool,
}

impl Write for LogLineWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let remaining = STARTUP_LOG_LINE_BYTES.saturating_sub(self.bytes.len());
        self.bytes
            .extend_from_slice(&buf[..buf.len().min(remaining)]);
        self.truncated |= buf.len() > remaining;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for LogLineWriter {
    fn drop(&mut self) {
        if self.bytes.is_empty() {
            return;
        }
        let line = bounded_log_line(&self.bytes, self.truncated);
        if publish(Event::Log(line.clone())) {
            return;
        }
        if let Ok(mut sink) = STARTUP_LOG_SINK.lock() {
            if let Some(buffer) = sink.as_mut() {
                if buffer.lines.len() == STARTUP_LOG_CAPACITY {
                    buffer.lines.pop_front();
                    buffer.dropped = buffer.dropped.saturating_add(1);
                }
                buffer.lines.push_back(line);
                return;
            }
        }
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(line.as_bytes());
        let _ = stderr.flush();
    }
}

fn bounded_log_line(bytes: &[u8], truncated: bool) -> String {
    let mut line = String::from_utf8_lossy(bytes).into_owned();
    if !truncated {
        return line;
    }
    // A byte cap can land inside an ANSI control sequence. Remove terminal
    // controls from truncated events, then append an explicit marker so the
    // next line cannot inherit a half-written style or cursor command.
    line = console::strip_ansi_codes(&line).into_owned();
    const SUFFIX: &str = " … [truncated]\n";
    let maximum = STARTUP_LOG_LINE_BYTES.saturating_sub(SUFFIX.len());
    let mut end = line.len().min(maximum);
    while !line.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    line.truncate(end);
    line.push_str(SUFFIX);
    line
}

#[derive(Clone, Copy)]
pub(crate) struct LogMakeWriter;

impl<'a> MakeWriter<'a> for LogMakeWriter {
    type Writer = LogLineWriter;

    fn make_writer(&'a self) -> Self::Writer {
        LogLineWriter {
            bytes: Vec::with_capacity(STARTUP_LOG_LINE_BYTES),
            truncated: false,
        }
    }
}

pub(crate) fn start(
    mode: OperatorUiArg,
    text_logs: bool,
    model: String,
    family: String,
    endpoint: String,
    max_slots: u32,
) -> Result<Option<OperatorUiGuard>> {
    let active = activation_for_current_process(mode, text_logs)?;
    if !active {
        return Ok(None);
    }

    let (sender, receiver) = mpsc::sync_channel(EVENT_CAPACITY);
    let mut sink = EVENT_SINK
        .lock()
        .map_err(|_| anyhow::anyhow!("operator dashboard event sink poisoned"))?;
    anyhow::ensure!(sink.is_none(), "operator dashboard already active");
    let publisher = Arc::new(EventPublisher {
        sender: sender.clone(),
        lifecycle: Mutex::new(LifecycleState::default()),
    });
    *sink = Some(publisher.clone());
    EVENT_SINK_STOPPING.store(false, Ordering::Release);
    drop(sink);
    let thread = match std::thread::Builder::new()
        .name("hf2q-operator-ui".into())
        .spawn(move || render_loop(receiver, publisher, model, family, endpoint, max_slots))
    {
        Ok(thread) => thread,
        Err(error) => {
            if let Ok(mut sink) = EVENT_SINK.lock() {
                *sink = None;
            }
            return Err(error).context("spawn hf2q operator dashboard");
        }
    };
    Ok(Some(OperatorUiGuard {
        sender: Some(sender),
        thread: Some(thread),
    }))
}

pub(crate) fn validate_mode(mode: OperatorUiArg, text_logs: bool) -> Result<()> {
    let _ = activation_for_current_process(mode, text_logs)?;
    Ok(())
}

fn activation_for_current_process(mode: OperatorUiArg, text_logs: bool) -> Result<bool> {
    resolve_activation(
        mode,
        text_logs,
        io::stderr().is_terminal(),
        std::env::var_os("CI").is_some(),
        std::env::var("TERM").ok().as_deref(),
    )
}

fn resolve_activation(
    mode: OperatorUiArg,
    text_logs: bool,
    stderr_tty: bool,
    ci: bool,
    term: Option<&str>,
) -> Result<bool> {
    match mode {
        OperatorUiArg::Plain => Ok(false),
        OperatorUiArg::Auto => Ok(text_logs && stderr_tty && !ci && term != Some("dumb")),
        OperatorUiArg::Dashboard => {
            anyhow::ensure!(
                text_logs,
                "--operator-ui dashboard cannot be combined with --log-format json"
            );
            anyhow::ensure!(
                stderr_tty,
                "--operator-ui dashboard requires an interactive stderr terminal"
            );
            Ok(true)
        }
    }
}

pub(crate) fn request_started(
    family: &'static str,
    id: u64,
    slot: Option<u32>,
    mode: &'static str,
    prompt_tokens: usize,
    max_tokens: usize,
) {
    let _ = publish(Event::Started {
        key: RequestKey { family, id },
        slot,
        mode,
        prompt_tokens,
        max_tokens,
    });
}

pub(crate) fn track_request(
    family: &'static str,
    id: u64,
    slot: Option<u32>,
    mode: &'static str,
    prompt_tokens: usize,
    max_tokens: usize,
) -> Option<RequestLifecycle> {
    let publisher = EVENT_SINK.lock().ok()?.as_ref()?.clone();
    Some(track_with(publisher, RequestKey { family, id }, slot, mode, prompt_tokens, max_tokens))
}

fn track_with(
    publisher: Arc<EventPublisher>,
    key: RequestKey,
    slot: Option<u32>,
    mode: &'static str,
    prompt_tokens: usize,
    max_tokens: usize,
) -> RequestLifecycle {
    publisher.publish(Event::Started { key, slot, mode, prompt_tokens, max_tokens });
    RequestLifecycle { key, publisher }
}

pub(crate) fn prefill_planned(
    family: &'static str,
    id: u64,
    cached_tokens: usize,
    work_tokens: usize,
) {
    let _ = publish(Event::PrefillPlanned {
        key: RequestKey { family, id },
        cached_tokens,
        work_tokens,
    });
}

pub(crate) fn prefill_progress(
    family: &'static str,
    id: u64,
    processed_tokens: usize,
    work_tokens: usize,
    tokens_per_second: f64,
) {
    let _ = publish(Event::PrefillProgress {
        key: RequestKey { family, id },
        processed_tokens,
        work_tokens,
        tokens_per_second,
    });
}

pub(crate) fn decode_progress(
    family: &'static str,
    id: u64,
    generated_tokens: usize,
    max_tokens: usize,
    tokens_per_second: f64,
) {
    let _ = publish(Event::DecodeProgress {
        key: RequestKey { family, id },
        generated_tokens,
        max_tokens,
        tokens_per_second,
        thinking_tokens: None,
        thinking_budget: None,
        thinking_forced_closed: false,
        answer_event_delivered: false,
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen_decode_progress(
    id: u64,
    generated_tokens: usize,
    max_tokens: usize,
    tokens_per_second: f64,
    thinking_tokens: Option<usize>,
    thinking_budget: Option<usize>,
    thinking_forced_closed: bool,
    answer_event_delivered: bool,
) {
    let _ = publish(Event::DecodeProgress {
        key: RequestKey {
            family: "qwen35",
            id,
        },
        generated_tokens,
        max_tokens,
        tokens_per_second,
        thinking_tokens,
        thinking_budget,
        thinking_forced_closed,
        answer_event_delivered,
    });
}

pub(crate) fn request_finished(family: &'static str, id: u64, outcome: &'static str) {
    let _ = publish(Event::Finished {
        key: RequestKey { family, id },
        outcome,
    });
}

pub(crate) fn engine_unhealthy(reason: String) {
    if let Ok(mut failure) = ENGINE_FAILURE.lock() {
        failure.get_or_insert_with(|| reason.clone());
    }
    let _ = publish(Event::Unhealthy(reason));
}

/// Transition the dashboard from listener-bound startup to an HTTP-ready
/// state. Callers emit this only after a real `/health` response succeeds.
pub(crate) fn http_ready() {
    let _ = publish(Event::HttpReady);
}

/// Returns true whenever a dashboard owns the log line, including when its
/// bounded queue is full and the line is deliberately dropped.
fn publish(event: Event) -> bool {
    let publisher = EVENT_SINK.lock().ok().and_then(|sink| sink.clone());
    publisher.is_some_and(|publisher| {
        EVENT_SINK_STOPPING.load(Ordering::Acquire) || publisher.publish(event)
    })
}

/// Persist before attempting the best-effort wakeup. In particular, a full
/// log queue cannot discard Started or Finished. This critical section does
/// bounded in-memory work only; rendering and terminal I/O happen outside it.
fn enqueue(
    sender: &SyncSender<Event>,
    event: Event,
    lifecycle: &Mutex<LifecycleState>,
) -> bool {
    let event = match event {
        Event::Log(_) | Event::Stop => event,
        Event::Unhealthy(reason) => {
            if let Ok(mut lifecycle) = lifecycle.lock() {
                lifecycle.fail_active();
            }
            Event::Unhealthy(reason)
        }
        event => {
            if let Ok(mut lifecycle) = lifecycle.lock() {
                apply_lifecycle_event(&mut lifecycle, event);
            }
            Event::Wake
        }
    };
    match sender.try_send(event) {
        Ok(()) | Err(mpsc::TrySendError::Full(_)) => true,
        Err(mpsc::TrySendError::Disconnected(_)) => false,
    }
}

fn render_loop(
    receiver: Receiver<Event>,
    publisher: Arc<EventPublisher>,
    model: String,
    family: String,
    endpoint: String,
    max_slots: u32,
) {
    let mut state = DashboardState {
        model,
        family,
        endpoint,
        max_slots,
        started: Instant::now(),
        lifecycle: LifecycleState::default(),
        logs: VecDeque::new(),
        unhealthy: None,
        http_ready: false,
    };
    enter_terminal();
    let _terminal = TerminalGuard;
    let mut running = true;
    while running && !EVENT_SINK_STOPPING.load(Ordering::Acquire) {
        match receiver.recv_timeout(REDRAW_INTERVAL) {
            Ok(event) => running = apply_event(&mut state, event),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        // Bound each drain so continuous log traffic cannot starve a redraw
        // or lifecycle reconciliation.
        for _ in 0..EVENT_CAPACITY {
            if EVENT_SINK_STOPPING.load(Ordering::Acquire) {
                break;
            }
            let Ok(event) = receiver.try_recv() else {
                break;
            };
            if !apply_event(&mut state, event) {
                running = false;
                break;
            }
        }
        if let Ok(lifecycle) = publisher.lifecycle.lock() {
            state.lifecycle.clone_from(&lifecycle);
            state.http_ready = lifecycle.http_ready;
        }
        if state.unhealthy.is_none() {
            let sticky = ENGINE_FAILURE
                .lock()
                .ok()
                .and_then(|failure| failure.clone());
            if let Some(reason) = sticky {
                apply_event(&mut state, Event::Unhealthy(reason));
            }
        }
        let now = Instant::now();
        state.lifecycle.requests.retain(|_, request| {
            request
                .finished_at
                .is_none_or(|finished| now.duration_since(finished) < FINISHED_RETENTION)
        });
        draw(&state);
    }
}

fn apply_lifecycle_event(state: &mut LifecycleState, event: Event) {
    match event {
        Event::Started {
            key,
            slot,
            mode,
            prompt_tokens,
            max_tokens,
        } => {
            if state.requests.get(&key).is_some_and(|request| request.finished_at.is_none()) {
                return;
            }
            // Legacy scheduler IDs restart when an engine is reloaded. A
            // finished key may therefore identify new work. Remove its old
            // history entries so eviction cannot remove the new active row.
            state.finished.retain(|finished| *finished != key);
            state.totals.admitted += 1;
            state.requests.insert(
                key,
                RequestView {
                    key,
                    slot,
                    mode,
                    phase: Phase::Queued,
                    prompt_tokens,
                    max_tokens,
                    cached_tokens: 0,
                    completed_tokens: 0,
                    work_tokens: prompt_tokens,
                    generated_tokens: 0,
                    thinking_tokens: None,
                    thinking_budget: None,
                    thinking_forced_closed: false,
                    answer_event_delivered: false,
                    rate: 0.0,
                    started: Instant::now(),
                    finished_at: None,
                },
            );
        }
        Event::PrefillPlanned {
            key,
            cached_tokens,
            work_tokens,
        } => {
            if let Some(request) = state.requests.get_mut(&key)
                .filter(|request| request.finished_at.is_none())
            {
                request.phase = Phase::Prefill;
                request.cached_tokens = cached_tokens;
                request.work_tokens = work_tokens;
                request.completed_tokens = 0;
            }
        }
        Event::PrefillProgress {
            key,
            processed_tokens,
            work_tokens,
            tokens_per_second,
        } => {
            if let Some(request) = state.requests.get_mut(&key)
                .filter(|request| request.finished_at.is_none())
            {
                request.phase = Phase::Prefill;
                request.completed_tokens = processed_tokens;
                request.work_tokens = work_tokens;
                request.rate = tokens_per_second;
            }
        }
        Event::DecodeProgress {
            key,
            generated_tokens,
            max_tokens,
            tokens_per_second,
            thinking_tokens,
            thinking_budget,
            thinking_forced_closed,
            answer_event_delivered,
        } => {
            if let Some(request) = state.requests.get_mut(&key)
                .filter(|request| request.finished_at.is_none())
            {
                request.phase = Phase::Decode;
                request.generated_tokens = generated_tokens;
                request.max_tokens = max_tokens;
                request.rate = tokens_per_second;
                request.thinking_tokens = thinking_tokens;
                request.thinking_budget = thinking_budget;
                request.thinking_forced_closed = thinking_forced_closed;
                request.answer_event_delivered = answer_event_delivered;
            }
        }
        Event::Finished { key, outcome } => state.finish(key, outcome),
        Event::SlotAssigned { key, slot } => {
            if let Some(request) = state.requests.get_mut(&key)
                .filter(|request| request.finished_at.is_none())
            {
                request.slot = Some(slot);
            }
        }
        Event::HttpReady => state.http_ready = true,
        Event::Wake | Event::Unhealthy(_) | Event::Log(_) | Event::Stop => {}
    }
}

fn apply_event(state: &mut DashboardState, event: Event) -> bool {
    match event {
        Event::Unhealthy(reason) => {
            if state.unhealthy.is_some() {
                return true;
            }
            // The worker is gone: no further progress events will arrive for
            // in-flight rows, so mark them failed instead of leaving a frozen
            // prefill/decode line, and record a lifecycle event line.
            state.lifecycle.fail_active();
            let line = console::strip_ansi_codes(&reason).trim().to_owned();
            state.logs.push_back(format!("ERROR engine failed: {line}"));
            while state.logs.len() > MAX_LOG_LINES {
                state.logs.pop_front();
            }
            state.unhealthy = Some(reason);
        }
        Event::HttpReady => state.http_ready = true,
        Event::Log(line) => {
            let line = console::strip_ansi_codes(&line).trim().to_owned();
            if !line.is_empty() && operator_log_is_not_request_progress(&line) {
                state.logs.push_back(line);
                while state.logs.len() > MAX_LOG_LINES {
                    state.logs.pop_front();
                }
            }
        }
        Event::Stop => return false,
        event => apply_lifecycle_event(&mut state.lifecycle, event),
    }
    true
}

fn operator_log_is_not_request_progress(line: &str) -> bool {
    !STRUCTURED_PROGRESS_MESSAGES
        .iter()
        .any(|message| line.contains(message))
}

#[cfg(test)]
pub(crate) struct RequestCapture {
    key: RequestKey,
    publisher: Arc<EventPublisher>,
    _receiver: Receiver<Event>,
}

#[cfg(test)]
impl RequestCapture {
    pub(crate) fn rendered(&self) -> String {
        let state = self.publisher.lifecycle.lock().unwrap();
        render::render_request(&state.requests[&self.key], 240)
    }

    pub(crate) fn totals(&self) -> (u64, u64, u64, u64) {
        let totals = self.publisher.lifecycle.lock().unwrap().totals;
        (totals.admitted, totals.complete, totals.cancelled, totals.failed)
    }
}

#[cfg(test)]
pub(crate) fn capture_request() -> (RequestLifecycle, RequestCapture) {
    let (sender, receiver) = mpsc::sync_channel(1);
    sender.try_send(Event::Log("stalled terminal".into())).unwrap();
    let publisher = Arc::new(EventPublisher {
        sender,
        lifecycle: Mutex::new(LifecycleState::default()),
    });
    let key = RequestKey { family: "deepseek41", id: 1 };
    let lifecycle = track_with(publisher.clone(), key, Some(0), "serial-unary", 3, 1);
    (lifecycle, RequestCapture { key, publisher, _receiver: receiver })
}

#[cfg(test)]
mod tests {
    use super::render::{format_duration, progress_bar, render_request};
    use super::*;

    #[test]
    fn progress_bar_is_bounded() {
        assert_eq!(progress_bar(-1.0, 4), "░░░░");
        assert_eq!(progress_bar(50.0, 4), "██░░");
        assert_eq!(progress_bar(101.0, 4), "████");
    }

    #[test]
    fn duration_is_compact() {
        assert_eq!(format_duration(Duration::from_secs(9)), "9s");
        assert_eq!(format_duration(Duration::from_secs(69)), "1m09s");
    }

    #[test]
    fn activation_preserves_plain_machine_output_and_fails_closed_when_forced() {
        assert!(
            !resolve_activation(OperatorUiArg::Auto, true, false, false, Some("xterm"))
                .expect("auto pipe")
        );
        assert!(
            !resolve_activation(OperatorUiArg::Auto, false, true, false, Some("xterm"))
                .expect("auto JSON")
        );
        assert!(
            !resolve_activation(OperatorUiArg::Auto, true, true, true, Some("xterm"))
                .expect("auto CI")
        );
        assert!(
            !resolve_activation(OperatorUiArg::Plain, true, true, false, Some("xterm"))
                .expect("plain")
        );
        assert!(
            resolve_activation(OperatorUiArg::Dashboard, true, true, false, Some("xterm"))
                .expect("forced dashboard")
        );
        assert!(
            resolve_activation(OperatorUiArg::Dashboard, false, true, false, Some("xterm"))
                .is_err()
        );
        assert!(
            resolve_activation(OperatorUiArg::Dashboard, true, false, false, Some("xterm"))
                .is_err()
        );
    }

    #[test]
    fn recent_events_suppress_progress_that_has_a_structured_row() {
        assert!(!operator_log_is_not_request_progress(
            "INFO hf2q: Qwen35 bounded prefill chunk complete slot=1"
        ));
        assert!(!operator_log_is_not_request_progress(
            "INFO hf2q: DeepSeek-V4 decode progress request_id=2"
        ));
        assert!(operator_log_is_not_request_progress(
            "WARN hf2q: request rejected by physical KV budget"
        ));
    }

    #[test]
    fn tracing_event_storage_is_bounded_utf8_and_terminal_safe() {
        let mut writer = LogLineWriter {
            bytes: Vec::with_capacity(STARTUP_LOG_LINE_BYTES),
            truncated: false,
        };
        let payload = format!("\u{1b}[31m{}é", "x".repeat(STARTUP_LOG_LINE_BYTES * 2));
        assert_eq!(writer.write(payload.as_bytes()).unwrap(), payload.len());
        assert_eq!(writer.bytes.len(), STARTUP_LOG_LINE_BYTES);
        assert!(writer.truncated);
        let line = bounded_log_line(&writer.bytes, writer.truncated);
        assert!(line.len() <= STARTUP_LOG_LINE_BYTES);
        assert!(!line.contains('\u{1b}'));
        assert!(line.ends_with("[truncated]\n"));
        writer.bytes.clear();
    }

    #[test]
    fn state_tracks_cached_suffix_progress_without_log_lines() {
        let mut state = DashboardState {
            model: "test".into(),
            family: "qwen35".into(),
            endpoint: "http://127.0.0.1:8081".into(),
            max_slots: 4,
            started: Instant::now(),
            lifecycle: LifecycleState::default(),
            logs: VecDeque::new(),
            unhealthy: None,
            http_ready: false,
        };
        let key = RequestKey {
            family: "qwen35",
            id: 7,
        };
        assert!(apply_event(
            &mut state,
            Event::Started {
                key,
                slot: Some(1),
                mode: "slot-stream",
                prompt_tokens: 99_029,
                max_tokens: 8_192,
            }
        ));
        assert!(apply_event(
            &mut state,
            Event::PrefillPlanned {
                key,
                cached_tokens: 99_007,
                work_tokens: 22,
            }
        ));
        assert!(apply_event(
            &mut state,
            Event::PrefillProgress {
                key,
                processed_tokens: 11,
                work_tokens: 22,
                tokens_per_second: 110.0,
            }
        ));

        let request = state.lifecycle.requests.get(&key).expect("request row");
        assert_eq!(request.phase, Phase::Prefill);
        assert_eq!(request.cached_tokens, 99_007);
        assert_eq!(request.completed_tokens, 11);
        assert_eq!(request.work_tokens, 22);
        let row = render_request(request, 160);
        assert!(row.contains("50.0%"));
        assert!(row.contains("cache   99007"));
        assert!(state.logs.is_empty());

        assert!(apply_event(
            &mut state,
            Event::DecodeProgress {
                key,
                generated_tokens: 2_459,
                max_tokens: 8_192,
                tokens_per_second: 13.4,
                thinking_tokens: Some(2_048),
                thinking_budget: Some(2_048),
                thinking_forced_closed: true,
                answer_event_delivered: false,
            }
        ));
        let row = render_request(state.lifecycle.requests.get(&key).expect("decode row"), 240);
        assert!(row.contains("completion  2459/8192"));
        assert!(row.contains("think capped 2048/2048"));
        assert!(row.contains("output pending"));
        assert!(row.contains("prompt 99029 cache 99007"));

        assert!(apply_event(
            &mut state,
            Event::DecodeProgress {
                key,
                generated_tokens: 2_460,
                max_tokens: 8_192,
                tokens_per_second: 13.4,
                thinking_tokens: Some(2_048),
                thinking_budget: Some(2_048),
                thinking_forced_closed: true,
                answer_event_delivered: true,
            }
        ));
        let row = render_request(state.lifecycle.requests.get(&key).expect("answer row"), 240);
        assert!(row.contains("output started"));

        assert!(apply_event(
            &mut state,
            Event::Unhealthy("engine_unhealthy: restart required".into())
        ));
        assert_eq!(
            state.unhealthy.as_deref(),
            Some("engine_unhealthy: restart required")
        );
    }

    #[test]
    fn engine_failure_replaces_frozen_progress_with_failed_rows_and_event_line() {
        let mut state = DashboardState {
            model: "test".into(),
            family: "qwen35".into(),
            endpoint: "http://127.0.0.1:8081".into(),
            max_slots: 4,
            started: Instant::now(),
            lifecycle: LifecycleState::default(),
            logs: VecDeque::new(),
            unhealthy: None,
            http_ready: true,
        };
        let key = RequestKey {
            family: "qwen35",
            id: 3,
        };
        apply_event(
            &mut state,
            Event::Started {
                key,
                slot: Some(0),
                mode: "slot-stream",
                prompt_tokens: 1_000,
                max_tokens: 64,
            },
        );
        apply_event(
            &mut state,
            Event::PrefillProgress {
                key,
                processed_tokens: 500,
                work_tokens: 1_000,
                tokens_per_second: 100.0,
            },
        );
        let reason = "engine_failed: the inference engine stopped (engine thread panicked at x.rs:1: boom); restart `hf2q serve` to recover";
        assert!(apply_event(&mut state, Event::Unhealthy(reason.into())));

        let request = state.lifecycle.requests.get(&key).expect("row retained briefly");
        assert_eq!(request.phase, Phase::Failed);
        assert!(request.finished_at.is_some());
        let row = render_request(request, 160);
        assert!(row.contains("failed"), "{row}");
        assert!(!row.contains("ETA"), "{row}");
        assert_eq!(state.unhealthy.as_deref(), Some(reason));
        assert!(state
            .logs
            .back()
            .is_some_and(|line| line.starts_with("ERROR engine failed:") && line.contains("boom")));

        // A repeated failure event does not duplicate the event line.
        let logs = state.logs.len();
        assert!(apply_event(&mut state, Event::Unhealthy(reason.into())));
        assert_eq!(state.logs.len(), logs);
    }

    #[test]
    fn dashboard_requires_an_explicit_http_health_transition() {
        let mut state = DashboardState {
            model: "test".into(),
            family: "qwen35".into(),
            endpoint: "http://127.0.0.1:8081".into(),
            max_slots: 4,
            started: Instant::now(),
            lifecycle: LifecycleState::default(),
            logs: VecDeque::new(),
            unhealthy: None,
            http_ready: false,
        };
        assert!(!state.http_ready);
        assert!(apply_event(&mut state, Event::HttpReady));
        assert!(state.http_ready);
    }

    fn started(key: RequestKey, slot: u32) -> Event {
        Event::Started {
            key,
            slot: Some(slot),
            mode: "inflight-sse",
            prompt_tokens: 100,
            max_tokens: 10,
        }
    }

    #[test]
    fn saturated_queue_reconciles_admission_progress_and_one_terminal_transition() {
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.try_send(Event::Log("terminal is stalled".into())).unwrap();
        let lifecycle = Mutex::new(LifecycleState::default());
        let key = RequestKey { family: "deepseek41", id: 1 };
        assert!(enqueue(&sender, Event::Started {
            key, slot: None, mode: "inflight-sse", prompt_tokens: 100, max_tokens: 10,
        }, &lifecycle));
        assert!(enqueue(&sender, Event::SlotAssigned { key, slot: 2 }, &lifecycle));
        assert!(enqueue(&sender, Event::PrefillPlanned {
            key, cached_tokens: 80, work_tokens: 20,
        }, &lifecycle));
        assert!(enqueue(&sender, Event::PrefillProgress {
            key, processed_tokens: 20, work_tokens: 20, tokens_per_second: 10.0,
        }, &lifecycle));
        assert!(enqueue(&sender, Event::DecodeProgress {
            key, generated_tokens: 3, max_tokens: 10, tokens_per_second: 2.0,
            thinking_tokens: None, thinking_budget: None,
            thinking_forced_closed: false, answer_event_delivered: false,
        }, &lifecycle));
        for outcome in ["complete", "failed", "cancelled"] {
            assert!(enqueue(&sender, Event::Finished { key, outcome }, &lifecycle));
        }
        // A delayed progress update must not resurrect a terminal request.
        assert!(enqueue(&sender, Event::PrefillProgress {
            key, processed_tokens: 1, work_tokens: 20, tokens_per_second: 1.0,
        }, &lifecycle));
        assert!(enqueue(&sender, Event::HttpReady, &lifecycle));
        assert!(matches!(receiver.try_recv().unwrap(), Event::Log(_)));
        assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));

        let snapshot = lifecycle.lock().unwrap();
        let row = &snapshot.requests[&key];
        assert_eq!(row.slot, Some(2));
        assert_eq!(row.phase, Phase::Complete);
        assert_eq!((row.cached_tokens, row.completed_tokens, row.generated_tokens), (80, 20, 3));
        assert_eq!(snapshot.totals.admitted, 1);
        assert_eq!(snapshot.totals.complete, 1);
        assert_eq!(snapshot.totals.failed + snapshot.totals.cancelled, 0);
        assert!(snapshot.http_ready);
        let rendered = render_request(row, 160);
        assert!(rendered.contains("s2") && rendered.contains("done"));
        assert!(rendered.contains("cache 80") && rendered.contains("generated 3"));
    }

    #[test]
    fn stalled_terminal_history_is_bounded_without_losing_totals_or_reused_slots() {
        let (sender, _receiver) = mpsc::sync_channel(1);
        let lifecycle = Mutex::new(LifecycleState::default());
        let active = RequestKey { family: "deepseek41", id: 0 };
        enqueue(&sender, started(active, 1), &lifecycle);
        let count = (FINISHED_CAPACITY + EVENT_CAPACITY) as u64;
        for id in 1..=count {
            let key = RequestKey { family: "deepseek41", id };
            enqueue(&sender, started(key, 0), &lifecycle);
            enqueue(&sender, Event::Finished { key, outcome: "complete" }, &lifecycle);
        }
        // Late terminal delivery for an evicted request cannot affect the
        // current owner of its physical slot or count completion twice.
        let reused = RequestKey { family: "deepseek41", id: count + 1 };
        enqueue(&sender, started(reused, 0), &lifecycle);
        enqueue(&sender, Event::Finished {
            key: RequestKey { family: "deepseek41", id: 1 }, outcome: "failed",
        }, &lifecycle);
        let snapshot = lifecycle.lock().unwrap();
        assert_eq!(snapshot.requests.len(), FINISHED_CAPACITY + 2);
        assert_eq!(snapshot.finished.len(), FINISHED_CAPACITY);
        assert_eq!(snapshot.totals.admitted, count + 2);
        assert_eq!(snapshot.totals.complete, count);
        assert_eq!(snapshot.totals.failed, 0);
        assert_eq!(snapshot.requests[&active].phase, Phase::Queued);
        assert_eq!(snapshot.requests[&reused].phase, Phase::Queued);
    }

    #[test]
    fn reloaded_scheduler_keys_restart_activity_and_survive_terminal_history_eviction() {
        for family in ["qwen35", "gemma4"] {
            let (sender, _receiver) = mpsc::sync_channel(1);
            let lifecycle = Mutex::new(LifecycleState::default());
            let key = RequestKey { family, id: 0 };
            enqueue(&sender, started(key, 0), &lifecycle);
            enqueue(&sender, Event::Finished { key, outcome: "complete" }, &lifecycle);

            enqueue(&sender, started(key, 0), &lifecycle);
            {
                let snapshot = lifecycle.lock().unwrap();
                assert_eq!(snapshot.totals.admitted, 2);
                assert_eq!(snapshot.totals.complete, 1);
                assert_eq!(snapshot.requests[&key].phase, Phase::Queued);
                assert!(render_request(&snapshot.requests[&key], 160).contains("queued"));
            }
            enqueue(&sender, Event::Finished { key, outcome: "complete" }, &lifecycle);
            assert_eq!(lifecycle.lock().unwrap().totals.complete, 2);

            enqueue(&sender, started(key, 0), &lifecycle);
            let other_completions = FINISHED_CAPACITY as u64 + 1;
            for id in 1..=other_completions {
                let other = RequestKey { family, id };
                enqueue(&sender, started(other, 1), &lifecycle);
                enqueue(&sender, Event::Finished { key: other, outcome: "complete" }, &lifecycle);
            }
            {
                let snapshot = lifecycle.lock().unwrap();
                assert_eq!(snapshot.totals.admitted, 3 + other_completions);
                assert_eq!(snapshot.totals.complete, 2 + other_completions);
                let restarted = &snapshot.requests[&key];
                assert_eq!(restarted.phase, Phase::Queued);
                assert!(restarted.finished_at.is_none());
                assert!(render_request(restarted, 160).contains("queued"));
            }
            enqueue(&sender, Event::Finished { key, outcome: "complete" }, &lifecycle);
            let snapshot = lifecycle.lock().unwrap();
            assert_eq!(snapshot.totals.complete, 3 + other_completions);
            assert!(render_request(&snapshot.requests[&key], 160).contains("done"));
        }
    }

    #[test]
    fn saturated_queue_records_disconnect_and_engine_failure_without_stale_rows() {
        let (sender, _receiver) = mpsc::sync_channel(1);
        let lifecycle = Mutex::new(LifecycleState::default());
        let disconnected = RequestKey { family: "deepseek41", id: 1 };
        let failed = RequestKey { family: "deepseek41", id: 2 };
        enqueue(&sender, started(disconnected, 0), &lifecycle);
        enqueue(&sender, started(failed, 1), &lifecycle);
        enqueue(&sender, Event::Finished { key: disconnected, outcome: "cancelled" }, &lifecycle);
        enqueue(&sender, Event::Unhealthy("worker stopped".into()), &lifecycle);
        enqueue(&sender, Event::Finished { key: failed, outcome: "complete" }, &lifecycle);
        let snapshot = lifecycle.lock().unwrap();
        assert_eq!(snapshot.requests[&disconnected].phase, Phase::Cancelled);
        assert_eq!(snapshot.requests[&failed].phase, Phase::Failed);
        assert_eq!(snapshot.totals.admitted, 2);
        assert_eq!(snapshot.totals.cancelled, 1);
        assert_eq!(snapshot.totals.failed, 1);
        assert_eq!(snapshot.totals.complete, 0);
        assert!(snapshot.requests.values().all(|request| request.finished_at.is_some()));
    }

    #[test]
    fn dashboard_text_neutralizes_escape_newline_and_bidi_controls() {
        let rendered = super::render::truncate("name\u{1b}[31m\n\u{202e}\u{2066}", 80);
        assert!(!rendered.contains('\u{1b}'));
        assert!(!rendered.contains('\n'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(!rendered.contains('\u{2066}'));
        assert_eq!(rendered, "name�[31m���");
    }
}
