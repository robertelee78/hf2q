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

pub(crate) mod activity;
mod render;
mod waiting;
pub(crate) use waiting::Waiting;
use render::{draw, enter_terminal, restore_terminal, RESTORE};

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
static ON_SCREEN: AtomicBool = AtomicBool::new(false);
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
    /// It goes on under another key.
    LeftQueue {
        key: RequestKey,
    },
    Started {
        key: RequestKey,
        slot: Option<u32>,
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
    /// Drafting, context and conversations.
    offer: String,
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
        ON_SCREEN.store(false, Ordering::Release);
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
    offer: String,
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
    ON_SCREEN.store(true, Ordering::Release);
    EVENT_SINK_STOPPING.store(false, Ordering::Release);
    drop(sink);
    let thread = match std::thread::Builder::new()
        .name("hf2q-operator-ui".into())
        .spawn(move || render_loop(receiver, publisher, model, family, endpoint, offer))
    {
        Ok(thread) => thread,
        Err(error) => {
            if let Ok(mut sink) = EVENT_SINK.lock() {
                *sink = None;
            }
            ON_SCREEN.store(false, Ordering::Release);
            return Err(error).context("spawn hf2q operator dashboard");
        }
    };
    Ok(Some(OperatorUiGuard {
        sender: Some(sender),
        thread: Some(thread),
    }))
}

/// Whether the live screen has the terminal.
pub(crate) fn on_screen() -> bool {
    ON_SCREEN.load(Ordering::Acquire)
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
            anyhow::ensure!(
                term != Some("dumb"),
                "--operator-ui dashboard requires a terminal that can move the cursor (TERM is dumb)"
            );
            Ok(true)
        }
    }
}

pub(crate) fn request_started(
    family: &'static str,
    id: u64,
    slot: Option<u32>,
    prompt_tokens: usize,
    max_tokens: usize,
) {
    let _ = publish(Event::Started {
        key: RequestKey { family, id },
        slot,
        prompt_tokens,
        max_tokens,
    });
}

pub(crate) fn track_request(
    family: &'static str,
    id: u64,
    slot: Option<u32>,
    prompt_tokens: usize,
    max_tokens: usize,
) -> Option<RequestLifecycle> {
    let publisher = EVENT_SINK.lock().ok()?.as_ref()?.clone();
    Some(track_with(publisher, RequestKey { family, id }, slot, prompt_tokens, max_tokens))
}

fn track_with(
    publisher: Arc<EventPublisher>,
    key: RequestKey,
    slot: Option<u32>,
    prompt_tokens: usize,
    max_tokens: usize,
) -> RequestLifecycle {
    publisher.publish(Event::Started { key, slot, prompt_tokens, max_tokens });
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

/// A new worker took the place of one that failed.
pub(crate) fn engine_recovered() {
    if let Ok(mut failure) = ENGINE_FAILURE.lock() {
        *failure = None;
    }
    let _ = publish(Event::Wake);
}

/// End the process at once, with the person's terminal as it was. Neither a
/// lock nor a terminal that takes no output may hold this up.
#[cfg(unix)]
pub(crate) fn quit_at_once() -> ! {
    if EVENT_SINK.try_lock().map_or(true, |sink| sink.is_some()) {
        let restore = std::thread::spawn(|| {
            // SAFETY: writes a constant to stderr.
            unsafe { libc::write(2, RESTORE.as_ptr().cast(), RESTORE.len()) }
        });
        let started = Instant::now();
        while !restore.is_finished() && started.elapsed() < Duration::from_millis(200) {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    // SAFETY: only ends the process. What is on disk survives a kill.
    unsafe { libc::_exit(130) }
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
    offer: String,
) {
    let mut state = DashboardState {
        model,
        family,
        endpoint,
        offer,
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
        match ENGINE_FAILURE.lock().ok().and_then(|failure| failure.clone()) {
            Some(reason) => {
                apply_event(&mut state, Event::Unhealthy(reason));
            }
            None => state.unhealthy = None,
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
        Event::LeftQueue { key } => {
            if state.requests.get(&key).is_some_and(|request| request.finished_at.is_none()) {
                state.requests.remove(&key);
                state.totals.admitted -= 1;
            }
        }
        Event::Started {
            key,
            slot,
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
