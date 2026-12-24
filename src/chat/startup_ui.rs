//! Scrollback-preserving model-preparation UI for owned diagnostic chat.
//!
//! Interactive chat stdout or direct-serve stderr gets one live indicatif row.
//! Pipes and test captures keep stable line-oriented text with no ANSI. This
//! module never enters raw mode or an alternate screen.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use console::Style;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};

use crate::input::transfer_estimate::{TransferEstimate, TransferState, MAX_ETA_SECONDS};
use crate::serve::startup_progress::{
    format_duration, human_bytes, render_verified_ready, startup_clock_ms,
    terminal_safe_text as clean, LoadStage, StartupEvent, StartupInbox, StartupSnapshot,
};

const COPPER_256: u8 = 166;
const PLAIN_DOWNLOAD_HEARTBEAT: Duration = Duration::from_secs(10);

pub(crate) fn interactive_startup_enabled(output_is_tty: bool) -> bool {
    interactive_startup_enabled_for(
        output_is_tty,
        std::env::var_os("CI").is_some(),
        std::env::var("TERM").ok().as_deref(),
    )
}

fn interactive_startup_enabled_for(output_is_tty: bool, ci: bool, term: Option<&str>) -> bool {
    output_is_tty && !ci && term != Some("dumb")
}

#[derive(Clone, Copy)]
pub(crate) enum StartupOutput {
    Stdout,
    Stderr,
}

/// Wakeups may coalesce; producer-timestamped state, not the queue, is
/// authoritative. Only the owner finishes the row; publishers cannot outlive
/// its revocable output permission.
pub(crate) struct DirectStartupUi {
    publisher: DirectStartupPublisher,
    terminal: Arc<DirectTerminal>,
    finished: Receiver<()>,
    control: Arc<Mutex<DirectControl>>,
}

#[derive(Clone)]
pub(crate) struct DirectStartupPublisher {
    inbox: Arc<StartupInbox>,
    wake: SyncSender<()>,
}

#[derive(Default)]
struct DirectControl {
    announce: Option<Option<String>>,
    finish: Option<Option<(String, bool)>>,
}

impl DirectStartupPublisher {
    pub(crate) fn event(&self, event: StartupEvent) {
        self.inbox.publish(event);
        let _ = self.wake.try_send(());
    }
}

impl DirectStartupUi {
    pub(crate) fn with_terminal(interactive: bool, terminal: Arc<DirectTerminal>) -> Self {
        let interactive = interactive && terminal.can_render_interactive();
        let inbox = Arc::new(StartupInbox::default());
        let control = Arc::new(Mutex::new(DirectControl::default()));
        let (wake, receiver) = mpsc::sync_channel(1);
        let (done, finished) = mpsc::sync_channel(1);
        let publisher = DirectStartupPublisher { inbox: inbox.clone(), wake };
        let output = terminal.clone();
        let commands = control.clone();
        let _ = std::thread::Builder::new()
            .name("startup-presentation".into())
            .spawn(move || {
                let mut writer = DirectOutput(output.clone());
                let mut ui = if interactive {
                    StartupUi::with_draw_target(
                        &mut writer,
                        ProgressDrawTarget::term_like_with_hz(Box::new(DirectOutput(output.clone())), 12),
                    )
                } else {
                    StartupUi::new(&mut writer, false, StartupOutput::Stderr)
                };
                if let Some(bar) = ui.bar.as_ref() {
                    bar.enable_steady_tick(Duration::from_millis(90));
                }
                let mut sequence = 0;
                let mut last_heartbeat = Instant::now();
                loop {
                    let _ = receiver.recv_timeout(Duration::from_millis(100));
                    let (announce, finish) = {
                        let mut control = commands.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        (control.announce.take(), control.finish.take())
                    };
                    if let Some(target) = announce {
                        let _ = ui.announce_direct(target.as_deref());
                    }
                    for snapshot in inbox.pending(sequence) {
                        sequence = snapshot.sequence;
                        let _ = ui.snapshot(snapshot);
                    }
                    if let Some(finish) = finish {
                        if let Some((address, prepared)) = finish {
                            let _ = ui.listener_bound(&address, prepared);
                        }
                        drop(ui); // retries the complete clear before acknowledging
                        if output.enabled.load(Ordering::Acquire)
                            && !output.failed.load(Ordering::Acquire)
                        {
                            output.revoke();
                            let _ = done.try_send(());
                        }
                        return;
                    }
                    if last_heartbeat.elapsed() >= ui.heartbeat_interval() {
                        let _ = ui.heartbeat(ui.started.elapsed());
                        last_heartbeat = Instant::now();
                    }
                    if !output.enabled.load(Ordering::Acquire) {
                        return;
                    }
                }
            });
        Self { publisher, terminal, finished, control }
    }

    pub(crate) fn publisher(&self) -> DirectStartupPublisher {
        self.publisher.clone()
    }

    pub(crate) fn announce_direct(&self, target: Option<&str>) {
        self.control.lock().unwrap_or_else(std::sync::PoisonError::into_inner).announce =
            Some(target.map(str::to_owned));
        let _ = self.publisher.wake.try_send(());
    }

    pub(crate) fn event(&self, event: StartupEvent) {
        self.publisher.event(event);
    }

    pub(crate) fn listener_bound(&mut self, address: &str, model_prepared: bool) {
        self.finish(Some((address.to_owned(), model_prepared)));
    }

    fn finish(&mut self, listener: Option<(String, bool)>) {
        if !self.terminal.enabled.load(Ordering::Acquire) {
            return;
        }
        self.control.lock().unwrap_or_else(std::sync::PoisonError::into_inner).finish = Some(listener);
        let _ = self.publisher.wake.try_send(());
        let _ = self.finished.recv_timeout(Duration::from_millis(150));
        // Revoke also on timeout. The writer rechecks under its short I/O gate;
        // no steady tick or delayed snapshot may write into the later dashboard.
        self.terminal.revoke();
    }
}

impl Drop for DirectStartupUi {
    fn drop(&mut self) {
        self.finish(None);
    }
}

/// A direct renderer owns a separately opened, nonblocking terminal, not a
/// dup of stderr (dups share O_NONBLOCK flags on Darwin). Revocation and each
/// nonblocking syscall share a gate; the gate never spans model work.
#[derive(Debug)]
pub(crate) struct DirectTerminal {
    enabled: AtomicBool,
    failed: AtomicBool,
    // Serialize a complete write while allowing revocation between its short
    // nonblocking syscalls. Neither lock is ever held by the loader.
    serial: Mutex<()>,
    is_tty: bool,
    #[cfg(unix)]
    io: Mutex<Option<std::fs::File>>,
}

impl DirectTerminal {
    pub(crate) fn new() -> Self {
        let is_tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
        #[cfg(unix)]
        let file = {
            use std::os::unix::{ffi::OsStrExt, fs::OpenOptionsExt};
            let mut path = [0 as libc::c_char; 1024];
            if is_tty && unsafe { libc::ttyname_r(libc::STDERR_FILENO, path.as_mut_ptr(), path.len()) } == 0 {
                let path = unsafe { std::ffi::CStr::from_ptr(path.as_ptr()) };
                std::fs::OpenOptions::new().write(true)
                    .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC | libc::O_NOCTTY)
                    .open(std::path::Path::new(std::ffi::OsStr::from_bytes(path.to_bytes()))).ok()
            } else {
                None
            }
        };
        Self {
            enabled: AtomicBool::new(true),
            failed: AtomicBool::new(false),
            serial: Mutex::new(()),
            is_tty,
            #[cfg(unix)]
            io: Mutex::new(file),
        }
    }

    pub(crate) fn can_render_interactive(&self) -> bool {
        #[cfg(unix)]
        {
            self.is_tty && self.io.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
        }
        #[cfg(not(unix))]
        { false }
    }

    fn revoke(&self) {
        self.enabled.store(false, Ordering::Release);
        #[cfg(unix)]
        {
            // The terminal FD is nonblocking. Waiting here can only finish the
            // current short syscall, never a blocked terminal write.
            let mut io = self.io.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            io.take();
        }
    }

    fn write_bytes(&self, bytes: &[u8]) -> std::io::Result<usize> {
        #[cfg(unix)]
        { self.write_bytes_to(bytes, libc::STDERR_FILENO) }
        #[cfg(not(unix))]
        { std::io::stderr().write(bytes) }
    }

    #[cfg(unix)]
    fn write_bytes_to(&self, bytes: &[u8], inherited_fd: libc::c_int) -> std::io::Result<usize> {
        let _serial = self.serial.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // A reopened TTY needs no global stderr lock. Fallback line output
        // keeps that lock for the entire formatted line, outside the gate.
        let independent = self.io.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner).is_some();
        let stderr = std::io::stderr();
        let _stderr = (!independent).then(|| stderr.lock());
        let mut offset = 0;
        while offset < bytes.len() {
            let written = {
                let mut io = self.io.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if !self.enabled.load(Ordering::Acquire) {
                    return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "startup output revoked"));
                }
                if let Some(file) = io.as_mut() {
                    file.write(&bytes[offset..])
                } else {
                    let mut fd = libc::pollfd { fd: inherited_fd, events: libc::POLLOUT, revents: 0 };
                    let ready = unsafe { libc::poll(&mut fd, 1, 0) };
                    if ready < 0 {
                        Err(std::io::Error::last_os_error())
                    } else if ready > 0
                        && fd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0
                    {
                        Err(std::io::ErrorKind::BrokenPipe.into())
                    } else if ready > 0 && fd.revents & libc::POLLOUT != 0 {
                        // A pipe permits PIPE_BUF-sized writes; an inherited
                        // TTY fallback uses one byte per readiness observation.
                        // Never change the shared descriptor's O_NONBLOCK flag.
                        let count = (bytes.len() - offset).min(if self.is_tty { 1 } else { 512 });
                        let written = unsafe { libc::write(inherited_fd, bytes[offset..].as_ptr().cast(), count) };
                        if written < 0 { Err(std::io::Error::last_os_error()) }
                        else { Ok(written as usize) }
                    } else if ready > 0 {
                        Err(std::io::ErrorKind::BrokenPipe.into())
                    } else {
                        Err(std::io::ErrorKind::WouldBlock.into())
                    }
                }
            }; // release the revocation gate before retrying an unwritten suffix
            match written {
                Ok(0) => {
                    self.failed.store(true, Ordering::Release);
                    return Err(std::io::ErrorKind::WriteZero.into());
                }
                Ok(count) => offset += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => {
                    self.failed.store(true, Ordering::Release);
                    return Err(error);
                }
            }
        }
        Ok(offset)
    }
}

#[derive(Clone, Debug)]
struct DirectOutput(Arc<DirectTerminal>);

impl Write for DirectOutput {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.write_bytes(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }

    fn write_fmt(&mut self, arguments: std::fmt::Arguments<'_>) -> std::io::Result<()> {
        self.0.write_bytes(arguments.to_string().as_bytes()).map(|_| ())
    }
}

impl indicatif::TermLike for DirectOutput {
    fn width(&self) -> u16 {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let io = self.0.io.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let fd = io.as_ref().map_or(libc::STDERR_FILENO, AsRawFd::as_raw_fd);
            let mut size: libc::winsize = unsafe { std::mem::zeroed() };
            if unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut size) } == 0 && size.ws_col > 0 {
                return size.ws_col;
            }
        }
        80
    }

    fn move_cursor_up(&self, n: usize) -> std::io::Result<()> {
        if n == 0 { return Ok(()); }
        self.0.write_bytes(format!("\x1b[{n}A").as_bytes()).map(|_| ())
    }
    fn move_cursor_down(&self, n: usize) -> std::io::Result<()> {
        if n == 0 { return Ok(()); }
        self.0.write_bytes(format!("\x1b[{n}B").as_bytes()).map(|_| ())
    }
    fn move_cursor_right(&self, n: usize) -> std::io::Result<()> {
        if n == 0 { return Ok(()); }
        self.0.write_bytes(format!("\x1b[{n}C").as_bytes()).map(|_| ())
    }
    fn move_cursor_left(&self, n: usize) -> std::io::Result<()> {
        if n == 0 { return Ok(()); }
        self.0.write_bytes(format!("\x1b[{n}D").as_bytes()).map(|_| ())
    }
    fn write_line(&self, value: &str) -> std::io::Result<()> {
        self.0.write_bytes(format!("{value}\n").as_bytes()).map(|_| ())
    }
    fn write_str(&self, value: &str) -> std::io::Result<()> {
        self.0.write_bytes(value.as_bytes()).map(|_| ())
    }
    fn clear_line(&self) -> std::io::Result<()> {
        self.0.write_bytes(b"\r\x1b[2K").map(|_| ())
    }
    fn flush(&self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) struct StartupUi<'a, W: Write> {
    output: &'a mut W,
    bar: Option<ProgressBar>,
    use_color: bool,
    current_phase: String,
    current_detail: String,
    current_event: Option<StartupEvent>,
    timing_known: bool,
    last_sequence: u64,
    stage_started: Instant,
    last_real_update: Option<Instant>,
    completed_work: Option<u64>,
    started: std::time::Instant,
    last_download_line_percent: Option<u64>,
    last_download_line_at: Option<std::time::Instant>,
    last_download_line_state: Option<TransferState>,
}

impl<'a, W: Write> StartupUi<'a, W> {
    pub(crate) fn new(output: &'a mut W, interactive: bool, target: StartupOutput) -> Self {
        let use_color =
            interactive && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty());
        let bar = interactive.then(|| {
            let draw_target = match target {
                StartupOutput::Stdout => ProgressDrawTarget::stdout_with_hz(12),
                StartupOutput::Stderr => ProgressDrawTarget::stderr_with_hz(12),
            };
            let bar = ProgressBar::with_draw_target(None, draw_target);
            bar.set_style(spinner_style(use_color));
            bar.enable_steady_tick(Duration::from_millis(90));
            bar
        });
        Self {
            output,
            bar,
            use_color,
            current_phase: "waiting for the owned server's first preparation event".into(),
            current_detail: "waiting for the first preparation event; work unknown; ETA unknown"
                .into(),
            current_event: None,
            timing_known: false,
            last_sequence: 0,
            stage_started: Instant::now(),
            last_real_update: None,
            completed_work: None,
            started: std::time::Instant::now(),
            last_download_line_percent: None,
            last_download_line_at: None,
            last_download_line_state: None,
        }
    }

    fn with_draw_target(output: &'a mut W, draw_target: ProgressDrawTarget) -> Self {
        let bar = ProgressBar::with_draw_target(None, draw_target);
        let use_color = std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty());
        bar.set_style(spinner_style(use_color));
        Self {
            output,
            bar: Some(bar),
            use_color,
            current_phase: "waiting for the owned server's first preparation event".into(),
            current_detail: "waiting for the first preparation event; work unknown; ETA unknown"
                .into(),
            current_event: None,
            timing_known: false,
            last_sequence: 0,
            stage_started: Instant::now(),
            last_real_update: None,
            completed_work: None,
            started: std::time::Instant::now(),
            last_download_line_percent: None,
            last_download_line_at: None,
            last_download_line_state: None,
        }
    }

    pub(crate) fn announce_owned(&mut self, targeted: bool) -> Result<()> {
        if let Some(bar) = self.bar.as_ref() {
            bar.set_message(if targeted {
                "Inspecting local model stores"
            } else {
                "Starting an owned local hf2q server"
            });
        } else if targeted {
            writeln!(
                self.output,
                "starting an owned hf2q server for the requested model"
            )?;
            writeln!(
                self.output,
                "waiting for the owned server to inspect local model stores"
            )?;
            self.output.flush()?;
        } else {
            writeln!(self.output, "no local hf2q server found; starting one")?;
            self.output.flush()?;
        }
        Ok(())
    }

    pub(crate) fn announce_direct(&mut self, target: Option<&str>) -> Result<()> {
        let message = target.map_or_else(
            || "Starting the local hf2q server".to_owned(),
            |target| format!("Preparing {}", clean(target)),
        );
        self.current_phase = message.clone();
        if let Some(bar) = self.bar.as_ref() {
            bar.set_message(message);
        } else {
            writeln!(self.output, "{message}")?;
            self.output.flush()?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn event(&mut self, event: StartupEvent) -> Result<()> {
        if !event.wire_valid() {
            return Ok(());
        }
        self.observe_event(&event, Instant::now());
        self.render_event(event)
    }

    pub(crate) fn snapshot(&mut self, snapshot: StartupSnapshot) -> Result<()> {
        if !snapshot.wire_valid() || snapshot.sequence <= self.last_sequence {
            return Ok(());
        }
        self.last_sequence = snapshot.sequence;
        let now = Instant::now();
        self.observe_event(&snapshot.event, now);
        if let (Some(clock), Some(stage), Some(progress)) = (
            startup_clock_ms(), snapshot.stage_started_ms, snapshot.last_real_update_ms,
        ) {
            self.stage_started = now.checked_sub(Duration::from_millis(clock.saturating_sub(stage))).unwrap_or(now);
            self.last_real_update = now.checked_sub(Duration::from_millis(clock.saturating_sub(progress)));
            self.timing_known = true;
        } else {
            self.timing_known = false;
            self.last_real_update = None;
        }
        self.render_event(snapshot.event)
    }

    fn render_event(&mut self, event: StartupEvent) -> Result<()> {
        let Some(bar) = self.bar.as_ref() else {
            if let StartupEvent::HostedDownloadProgress {
                completed_bytes,
                total_bytes,
                estimate,
                ..
            } = &event
            {
                let percent = completed_bytes.saturating_mul(100) / total_bytes;
                let now = std::time::Instant::now();
                let advanced_milestone = self
                    .last_download_line_percent
                    .is_none_or(|previous| percent >= previous.saturating_add(5));
                // A short heartbeat keeps bounded line output visibly alive
                // through Xet's flat written-byte periods (#249).
                let heartbeat_due = self.last_download_line_at.is_none_or(|previous| {
                    now.duration_since(previous) >= PLAIN_DOWNLOAD_HEARTBEAT
                });
                let state_changed = self
                    .last_download_line_state
                    .is_some_and(|previous| previous != estimate.state);
                let finished = percent >= 100
                    && self
                        .last_download_line_percent
                        .is_none_or(|previous| previous < 100);
                if !finished && !advanced_milestone && !heartbeat_due && !state_changed {
                    return Ok(());
                }
                self.last_download_line_percent = Some(percent);
                self.last_download_line_at = Some(now);
                self.last_download_line_state = Some(estimate.state);
            } else {
                self.last_download_line_percent = None;
                self.last_download_line_at = None;
                self.last_download_line_state = None;
            }
            let status = self.activity_status(Instant::now());
            writeln!(self.output, "{} ({status})", event.render())?;
            self.output.flush()?;
            return Ok(());
        };

        match event {
            StartupEvent::LoadProgress { .. } => {
                reset_spinner(bar, self.use_color, self.current_detail.clone());
            }
            StartupEvent::LocalSearch {
                repository,
                requested_quant,
            } => {
                bar.set_style(spinner_style(self.use_color));
                bar.set_message(format!(
                    "Inspecting local stores for {}{}",
                    clean(&repository),
                    requested_quant
                        .map(|quant| format!(":{}", clean(&quant)))
                        .unwrap_or_default()
                ));
            }
            StartupEvent::LocalCandidate {
                quant,
                origin,
                bytes,
                filename,
            } => {
                history(
                    bar,
                    format!(
                        "found local {} `{}` • {} • {origin}",
                        clean(&quant),
                        clean(&filename),
                        human_bytes(bytes),
                        origin = origin.label()
                    ),
                    HistoryKind::Found,
                    self.use_color,
                );
                bar.set_style(spinner_style(self.use_color));
                bar.set_message("Inspecting bounded GGUF metadata and tensor directory");
            }
            StartupEvent::VerifyStart {
                artifact,
                bytes,
                filename,
            } => {
                bar.set_length(bytes);
                bar.set_position(0);
                bar.set_style(spinner_style(self.use_color));
                bar.set_message(format!(
                    "Verifying local {} `{}`",
                    clean(&artifact),
                    clean(&filename)
                ));
            }
            StartupEvent::VerifyProgress {
                artifact,
                completed_bytes,
                total_bytes,
                ..
            } => {
                bar.set_length(total_bytes);
                bar.set_position(completed_bytes);
                bar.set_style(spinner_style(self.use_color));
                bar.set_message(format!("Verifying local {}", clean(&artifact)));
            }
            StartupEvent::LocalReady {
                quant,
                origin,
                filename,
            } => {
                history(
                    bar,
                    format!(
                        "compatible local {} `{}` • {} • no model download or full-file hash needed",
                        clean(&quant),
                        clean(&filename),
                        origin.label()
                    ),
                    HistoryKind::Success,
                    self.use_color,
                );
                reset_spinner(bar, self.use_color, "Preparing the compatible local model");
            }
            StartupEvent::ModelPrepared {
                quant,
                origin,
                filename,
            } => {
                history(
                    bar,
                    format!(
                        "prepared {} `{}` • {} • managed model store",
                        clean(&quant),
                        clean(&filename),
                        origin.label()
                    ),
                    HistoryKind::Success,
                    self.use_color,
                );
                reset_spinner(bar, self.use_color, "Loading the prepared model");
            }
            StartupEvent::HubMetadata { repository } => {
                reset_spinner(
                    bar,
                    self.use_color,
                    format!(
                        "Querying exact-revision metadata for {} • no payload yet",
                        clean(&repository)
                    ),
                );
            }
            StartupEvent::HostedDownload { filename, bytes } => {
                history(
                    bar,
                    format!(
                        "selected hosted `{}` • {} • transfer: Hugging Face cache • final: managed-store symlink",
                        clean(&filename),
                        human_bytes(bytes)
                    ),
                    HistoryKind::Download,
                    self.use_color,
                );
                reset_spinner(
                    bar,
                    self.use_color,
                    format!(
                        "Downloading `{}` • {}",
                        clean(&filename),
                        human_bytes(bytes)
                    ),
                );
            }
            StartupEvent::HostedDownloadProgress {
                filename,
                completed_bytes,
                total_bytes,
                estimate,
                ..
            } => {
                bar.set_length(total_bytes);
                bar.set_position(completed_bytes);
                bar.set_style(spinner_style(self.use_color));
                bar.set_prefix(compact_download_status(&estimate));
                bar.set_message(format!("Downloading `{}`", clean(&filename)));
            }
            StartupEvent::ProjectorPrepare { filename, bytes } => {
                history(
                    bar,
                    format!(
                        "multimodal projector `{}` • {} • exact repository revision",
                        clean(&filename),
                        human_bytes(bytes)
                    ),
                    HistoryKind::Download,
                    self.use_color,
                );
                reset_spinner(
                    bar,
                    self.use_color,
                    format!("Locating or downloading projector `{}`", clean(&filename)),
                );
            }
            StartupEvent::NativeConversion { repository, quant } => {
                history(
                    bar,
                    format!(
                        "no compatible hosted GGUF • native {} conversion selected",
                        clean(&quant)
                    ),
                    HistoryKind::Convert,
                    self.use_color,
                );
                reset_spinner(
                    bar,
                    self.use_color,
                    format!(
                        "Checking/downloading missing source weights for {}, then converting to {}",
                        clean(&repository),
                        clean(&quant)
                    ),
                );
            }
            StartupEvent::TextLoad {
                quant,
                bytes,
                filename,
            } => {
                history(
                    bar,
                    format!(
                        "loading {} `{}` • {} • work and ETA unknown",
                        clean(&quant), clean(&filename), human_bytes(bytes)
                    ),
                    HistoryKind::Found,
                    self.use_color,
                );
                reset_spinner(bar, self.use_color, self.current_phase.clone());
            }
            StartupEvent::TextReady { elapsed_ms } => {
                history(
                    bar,
                    format!(
                        "text model loaded and warmed in {}",
                        format_duration(Duration::from_millis(elapsed_ms))
                    ),
                    HistoryKind::Success,
                    self.use_color,
                );
                reset_spinner(bar, self.use_color, "Finishing server startup");
            }
            StartupEvent::ProjectorLoad { bytes, filename } => reset_spinner(
                bar,
                self.use_color,
                format!(
                    "Loading multimodal projector `{}` • {}",
                    clean(&filename),
                    human_bytes(bytes)
                ),
            ),
            StartupEvent::ProjectorReady { elapsed_ms, picture_bytes } => {
                history(
                    bar,
                    format!(
                        "multimodal projector loaded and warmed in {} • pictures use up to {}",
                        format_duration(Duration::from_millis(elapsed_ms)),
                        human_bytes(picture_bytes)
                    ),
                    HistoryKind::Success,
                    self.use_color,
                );
                reset_spinner(bar, self.use_color, "Finishing server startup");
            }
            StartupEvent::TextOnlyFallback { reason } => {
                history(
                    bar,
                    format!("serving text-only • {}", reason.label()),
                    HistoryKind::Warning,
                    self.use_color,
                );
                reset_spinner(bar, self.use_color, "Finishing text-only server startup");
            }
        }
        self.update_live_row(Instant::now());
        Ok(())
    }

    fn observe_event(&mut self, event: &StartupEvent, now: Instant) {
        let phase = event.heartbeat_label();
        let completed = match event {
            StartupEvent::LoadProgress {
                completed_tensors, ..
            } => Some(*completed_tensors),
            StartupEvent::VerifyProgress {
                completed_bytes, ..
            }
            | StartupEvent::HostedDownloadProgress {
                completed_bytes, ..
            } => Some(*completed_bytes),
            _ => None,
        };
        let new_item = matches!(
            event,
            StartupEvent::VerifyStart { .. }
                | StartupEvent::HostedDownload { .. }
                | StartupEvent::TextLoad { .. }
                | StartupEvent::ProjectorLoad { .. }
        );
        if phase != self.current_phase || new_item {
            self.stage_started = now;
            self.last_real_update = Some(now);
            self.completed_work = completed;
        } else if completed
            .is_some_and(|count| self.completed_work.is_none_or(|previous| count > previous))
        {
            self.last_real_update = Some(now);
            self.completed_work = completed;
        }
        self.current_phase = phase;
        self.current_event = Some(event.clone());
        self.timing_known = true;
        self.current_detail = match event {
            StartupEvent::LoadProgress { .. }
            | StartupEvent::VerifyProgress { .. }
            | StartupEvent::HostedDownloadProgress { .. } => event.render(),
            _ => format!("{}; work unknown; ETA unknown", self.current_phase),
        };
    }

    fn activity_status(&self, now: Instant) -> String {
        let age = self.last_real_update.map_or_else(
            || "last real update unknown".to_owned(),
            |last| {
                format!(
                    "last real update {} ago",
                    format_duration(now.duration_since(last))
                )
            },
        );
        let eta = self
            .file_check_eta()
            .map_or_else(String::new, |eta| format!("{eta}; "));
        format!(
            "{eta}stage elapsed {}; {age}",
            if self.timing_known {
                format_duration(now.duration_since(self.stage_started))
            } else {
                "unknown".into()
            }
        )
    }

    /// Only file checks have uniform work, so only they get an estimate. It
    /// uses measured bytes at the last real update, never the current clock.
    fn file_check_eta(&self) -> Option<String> {
        let Some(StartupEvent::LoadProgress {
            stage: LoadStage::ModelVerification,
            completed_tensors: done,
            total_tensors: Some(total),
        }) = self.current_event.as_ref()
        else {
            return None;
        };
        let spent = self
            .last_real_update
            .filter(|_| self.timing_known && *done > 0)?
            .saturating_duration_since(self.stage_started)
            .as_secs_f64();
        let left = spent * total.saturating_sub(*done) as f64 / *done as f64;
        (spent >= 1.0 && left < MAX_ETA_SECONDS as f64)
            .then(|| format!("about {} left", format_duration(Duration::from_secs_f64(left))))
    }

    fn update_live_row(&self, now: Instant) {
        let Some(bar) = self.bar.as_ref() else { return };
        let age = self.last_real_update.map_or_else(
            || "unknown".to_owned(),
            |last| format!("{}s", now.saturating_duration_since(last).as_secs()),
        );
        let stage = if self.timing_known {
            format!("{}s", now.saturating_duration_since(self.stage_started).as_secs())
        } else {
            "unknown".into()
        };
        let (work, eta, detail) = match self.current_event.as_ref() {
            Some(StartupEvent::LoadProgress { stage, completed_tensors, total_tensors }) => (
                total_tensors.map_or_else(|| "work unknown".into(), |total| match stage {
                    LoadStage::ModelVerification => stage.amount(*completed_tensors, total),
                    _ => format!("{completed_tensors}/{total}"),
                }),
                self.file_check_eta().unwrap_or_else(|| "ETA unknown".into()),
                stage.compact_label().into(),
            ),
            Some(StartupEvent::HostedDownloadProgress { completed_bytes, total_bytes, estimate, .. }) => (
                format!("{}/{}", human_bytes(*completed_bytes), human_bytes(*total_bytes)),
                estimate.eta_seconds.map_or_else(
                    || "ETA unknown".into(),
                    |eta| if eta >= MAX_ETA_SECONDS {
                        "ETA >24h".into()
                    } else {
                        format!("ETA {}", format_duration(Duration::from_secs(eta)))
                    },
                ),
                compact_download_status(estimate),
            ),
            Some(StartupEvent::VerifyProgress { completed_bytes, total_bytes, elapsed_ms, .. }) => {
                let eta = if *completed_bytes > 0 && *elapsed_ms > 0 {
                    let remaining_ms = u128::from(total_bytes.saturating_sub(*completed_bytes))
                        * u128::from(*elapsed_ms) / u128::from(*completed_bytes);
                    if remaining_ms >= u128::from(MAX_ETA_SECONDS) * 1000 {
                        "ETA >24h".into()
                    } else {
                        format!("ETA {}", format_duration(Duration::from_millis(remaining_ms as u64)))
                    }
                } else { "ETA unknown".into() };
                (format!("{}/{}", human_bytes(*completed_bytes), human_bytes(*total_bytes)), eta, self.current_phase.clone())
            }
            _ => ("work unknown".into(), "ETA unknown".into(), self.current_phase.clone()),
        };
        bar.set_style(spinner_style(self.use_color));
        // Essential evidence precedes the only truncatable field. This stays
        // visible at 80 columns even when the stage description is long.
        bar.set_prefix(format!("last real {age} | stage {stage} | {work} | {eta}"));
        bar.set_message(detail);
    }

    pub(crate) fn heartbeat_interval(&self) -> Duration {
        if self.bar.is_some() {
            Duration::from_secs(1)
        } else {
            PLAIN_DOWNLOAD_HEARTBEAT
        }
    }

    pub(crate) fn heartbeat(&mut self, elapsed: Duration) -> Result<()> {
        self.heartbeat_at(elapsed, Instant::now())
    }

    fn heartbeat_at(&mut self, elapsed: Duration, now: Instant) -> Result<()> {
        // A liveness tick only reads clocks. It never changes stage start,
        // completed work, or the timestamp of the last actual producer update.
        let status = self.activity_status(now);
        if self.bar.is_some() {
            self.update_live_row(now);
        } else {
            writeln!(
                self.output,
                "still {} ({}; startup {} elapsed)",
                self.current_detail,
                status,
                format_duration(elapsed)
            )?;
            self.output.flush()?;
        }
        Ok(())
    }

    pub(crate) fn ready(&mut self, address: &str) -> Result<()> {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
            writeln!(
                self.output,
                "{}  {}  {}",
                styled("✓ ready", BrandStyle::Success, self.use_color),
                clean(address),
                styled(
                    &format!("• startup {}", format_duration(self.started.elapsed())),
                    BrandStyle::Dim,
                    self.use_color,
                )
            )?;
        } else {
            writeln!(self.output, "{}", render_verified_ready(address))?;
        }
        self.output.flush()?;
        Ok(())
    }

    /// Finish direct-serve preparation without claiming HTTP health.
    ///
    /// Owned chat calls `ready` only after its parent has performed the HTTP
    /// health check. Direct serve has merely retained and bound the listener
    /// at this point; `axum::serve` has not begun polling yet.
    pub(crate) fn listener_bound(&mut self, address: &str, model_prepared: bool) -> Result<()> {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
            let detail = if model_prepared {
                format!(
                    "• model prepared in {} • starting HTTP service",
                    format_duration(self.started.elapsed())
                )
            } else {
                "• starting HTTP service • no model preloaded".to_owned()
            };
            writeln!(
                self.output,
                "{}  {}  {}",
                styled("✓ listener bound", BrandStyle::Success, self.use_color),
                clean(address),
                styled(&detail, BrandStyle::Dim, self.use_color)
            )?;
        } else if model_prepared {
            writeln!(
                self.output,
                "listen: model prepared; listener bound at {}; starting HTTP service",
                clean(address)
            )?;
        } else {
            writeln!(
                self.output,
                "listen: listener bound at {}; starting HTTP service; no model preloaded",
                clean(address)
            )?;
        }
        self.output.flush()?;
        Ok(())
    }
}

impl<W: Write> Drop for StartupUi<'_, W> {
    fn drop(&mut self) {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }
}

fn reset_spinner(bar: &ProgressBar, use_color: bool, message: impl Into<String>) {
    bar.reset();
    bar.set_prefix("");
    bar.set_style(spinner_style(use_color));
    bar.set_message(message.into());
}

fn spinner_style(use_color: bool) -> ProgressStyle {
    ProgressStyle::with_template(if use_color {
        " {spinner:.yellow} {prefix} {wide_msg:.white}"
    } else {
        " {spinner} {prefix} {wide_msg}"
    })
    .expect("static startup spinner template")
    .tick_strings(&["▹▹▹▹▹", "▸▹▹▹▹", "▹▸▹▹▹", "▹▹▸▹▹", "▹▹▹▸▹", "▹▹▹▹▸"])
}

fn compact_download_status(estimate: &TransferEstimate) -> String {
    let eta = |eta: u64| {
        if eta >= MAX_ETA_SECONDS {
            ">24h".to_owned()
        } else {
            format_duration(Duration::from_secs(eta))
        }
    };
    let idle = format_duration(Duration::from_millis(estimate.idle_ms));
    let mut status = match (
        estimate.state,
        estimate.bytes_per_second,
        estimate.eta_seconds,
    ) {
        (TransferState::Transferring, Some(rate), Some(remaining)) => {
            format!("{}/s ETA {}", human_bytes(rate), eta(remaining))
        }
        (TransferState::Buffering, _, Some(remaining)) => {
            format!("buffering {idle} ETA ~{}", eta(remaining))
        }
        (TransferState::Buffering, _, None) => format!("buffering {idle}"),
        (TransferState::Stalled, _, _) => format!("stalled {idle}"),
        (TransferState::Estimating, Some(rate), _) => {
            format!("{}/s ETA estimating", human_bytes(rate))
        }
        _ => "estimating".to_owned(),
    };
    if let Some(received) = estimate.host_received_bytes {
        status.push_str(&format!(" • host rx {}", human_bytes(received)));
    }
    status
}

#[derive(Clone, Copy)]
enum HistoryKind {
    Found,
    Success,
    Download,
    Convert,
    Warning,
}

fn history(bar: &ProgressBar, message: String, kind: HistoryKind, use_color: bool) {
    let (symbol, style) = match kind {
        HistoryKind::Found => ("●", BrandStyle::Cobalt),
        HistoryKind::Success => ("✓", BrandStyle::Success),
        HistoryKind::Download => ("↓", BrandStyle::Cobalt),
        HistoryKind::Convert => ("◆", BrandStyle::Copper),
        HistoryKind::Warning => ("!", BrandStyle::Warning),
    };
    bar.println(format!("  {}  {message}", styled(symbol, style, use_color)));
}

#[derive(Clone, Copy)]
enum BrandStyle {
    Copper,
    Cobalt,
    Success,
    Warning,
    Dim,
}

fn styled(value: &str, style: BrandStyle, enabled: bool) -> String {
    if !enabled {
        return value.to_owned();
    }
    let style = match style {
        BrandStyle::Copper => Style::new().color256(COPPER_256),
        BrandStyle::Cobalt => Style::new().blue(),
        BrandStyle::Success => Style::new().green(),
        BrandStyle::Warning => Style::new().yellow(),
        BrandStyle::Dim => Style::new().dim(),
    };
    style.apply_to(value).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use indicatif::TermLike;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug)]
    struct RecordingTerm {
        writes: Arc<Mutex<String>>,
        columns: u16,
    }

    impl Default for RecordingTerm {
        fn default() -> Self {
            Self { writes: Arc::default(), columns: 160 }
        }
    }

    #[cfg(unix)]
    fn startup_pty() -> (std::fs::File, std::fs::File) {
        use std::os::fd::FromRawFd;
        let mut master = -1;
        let mut slave = -1;
        let mut size = libc::winsize { ws_row: 24, ws_col: 80, ws_xpixel: 0, ws_ypixel: 0 };
        assert_eq!(unsafe {
            libc::openpty(&mut master, &mut slave, std::ptr::null_mut(),
                std::ptr::null_mut(), &mut size)
        }, 0);
        for fd in [master, slave] {
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            assert!(flags >= 0);
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) }, 0);
        }
        unsafe {
            (std::fs::File::from_raw_fd(master), std::fs::File::from_raw_fd(slave))
        }
    }

    impl RecordingTerm {
        fn contents(&self) -> String {
            self.writes.lock().unwrap().clone()
        }

        fn record(&self, value: &str) {
            self.writes.lock().unwrap().push_str(value);
        }
    }

    impl TermLike for RecordingTerm {
        fn width(&self) -> u16 {
            self.columns
        }

        fn move_cursor_up(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }

        fn move_cursor_down(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }

        fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }

        fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }

        fn write_line(&self, value: &str) -> std::io::Result<()> {
            self.record(value);
            self.record("\n");
            Ok(())
        }

        fn write_str(&self, value: &str) -> std::io::Result<()> {
            self.record(value);
            Ok(())
        }

        fn clear_line(&self) -> std::io::Result<()> {
            self.record("\n");
            Ok(())
        }

        fn flush(&self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn plain_startup_remains_stable_line_oriented_text() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
            ui.announce_owned(true).unwrap();
            ui.event(StartupEvent::LocalReady {
                quant: "Q6_K".into(),
                origin: crate::serve::startup_progress::StartupOrigin::ManualDownload,
                filename: "model.gguf".into(),
            })
            .unwrap();
            ui.ready("http://127.0.0.1:9123").unwrap();
        }
        let rendered = String::from_utf8(output).unwrap();
        assert!(!rendered.contains('\u{1b}'));
        assert!(rendered.contains("no model download or full-file hash needed"));
        assert!(rendered.contains("ready: verified hf2q endpoint"));
    }

    #[test]
    fn plain_download_progress_is_bounded_and_actionable() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
            ui.event(StartupEvent::HostedDownload {
                filename: "model-q4_k_m.gguf".into(),
                bytes: 100,
            })
            .unwrap();
            for completed in 0..=100 {
                ui.event(StartupEvent::HostedDownloadProgress {
                    filename: "model-q4_k_m.gguf".into(),
                    completed_bytes: completed,
                    total_bytes: 100,
                    elapsed_ms: completed * 100,
                    estimate: TransferEstimate {
                        state: TransferState::Transferring,
                        bytes_per_second: Some(10),
                        eta_seconds: Some((100 - completed) / 10),
                        ..TransferEstimate::default()
                    },
                })
                .unwrap();
            }
        }
        let rendered = String::from_utf8(output).unwrap();
        assert!(!rendered.contains('\u{1b}'));
        assert!(
            rendered.contains("into the Hugging Face cache"),
            "{rendered}"
        );
        assert!(rendered.contains("managed-store symlink"), "{rendered}");
        assert!(rendered.contains("5%"), "{rendered}");
        assert!(rendered.contains("100%"), "{rendered}");
        assert!(rendered.contains("ETA"), "{rendered}");
        assert!(rendered.lines().count() <= 23, "{rendered}");
    }

    #[test]
    fn plain_download_announces_buffering_and_stall_transitions() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
            let mut send = |state, idle_ms, eta_seconds| {
                ui.event(StartupEvent::HostedDownloadProgress {
                    filename: "model.gguf".into(),
                    completed_bytes: 10,
                    total_bytes: 100,
                    elapsed_ms: 1,
                    estimate: TransferEstimate {
                        state,
                        bytes_per_second: Some(1),
                        eta_seconds,
                        idle_ms,
                        ..TransferEstimate::default()
                    },
                })
                .unwrap();
            };
            send(TransferState::Transferring, 0, Some(90));
            send(TransferState::Transferring, 1_000, Some(90));
            send(TransferState::Buffering, 16_000, Some(90));
            send(TransferState::Buffering, 17_000, Some(90));
            send(TransferState::Stalled, 18_000, None);
        }
        let rendered = String::from_utf8(output).unwrap();
        assert_eq!(rendered.lines().count(), 3, "{rendered}");
        assert!(
            rendered.contains("buffering: nothing written for 16s"),
            "{rendered}"
        );
        assert!(
            rendered.contains("stalled: no progress for 18s"),
            "{rendered}"
        );
    }

    #[test]
    fn interactive_download_renderer_shows_cache_link_bytes_rate_and_eta() {
        let terminal = RecordingTerm::default();
        let mut output = Vec::new();
        let mut ui = StartupUi::with_draw_target(
            &mut output,
            ProgressDrawTarget::term_like(Box::new(terminal.clone())),
        );
        ui.event(StartupEvent::HostedDownload {
            filename: "model-q4_k_m.gguf".into(),
            bytes: 10 * 1024 * 1024,
        })
        .unwrap();
        ui.event(StartupEvent::HostedDownloadProgress {
            filename: "model-q4_k_m.gguf".into(),
            completed_bytes: 5 * 1024 * 1024,
            total_bytes: 10 * 1024 * 1024,
            elapsed_ms: 1_000,
            estimate: TransferEstimate {
                state: TransferState::Transferring,
                bytes_per_second: Some(5 * 1024 * 1024),
                eta_seconds: Some(1),
                host_received_bytes: Some(7 * 1024 * 1024),
                ..TransferEstimate::default()
            },
        })
        .unwrap();

        let rendered = terminal.contents();
        assert!(rendered.contains("Hugging Face cache"), "{rendered}");
        assert!(rendered.contains("managed-store symlink"), "{rendered}");
        assert!(rendered.contains("model-q4_k_m.gguf"), "{rendered}");
        assert!(rendered.contains("5.0 MiB/10.0 MiB"), "{rendered}");
        assert!(rendered.contains("5.0 MiB/s ETA 1s"), "{rendered}");
        assert!(rendered.contains("host rx 7.0 MiB"), "{rendered}");
        drop(ui);
        assert!(output.is_empty());
    }

    #[test]
    fn direct_listener_state_never_claims_http_verification() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stderr);
            ui.announce_direct(Some("owner/model:Q4_K_M")).unwrap();
            ui.listener_bound("http://127.0.0.1:9123", true).unwrap();
        }
        let rendered = String::from_utf8(output).unwrap();
        assert!(rendered.contains("listener bound"), "{rendered}");
        assert!(rendered.contains("starting HTTP service"), "{rendered}");
        assert!(!rendered.contains("verified"), "{rendered}");
        assert!(!rendered.contains("\u{1b}[?1049"), "{rendered}");
    }

    #[test]
    fn model_less_listener_never_claims_model_preparation() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stderr);
            ui.announce_direct(None).unwrap();
            ui.listener_bound("http://127.0.0.1:9123", false).unwrap();
        }
        let rendered = String::from_utf8(output).unwrap();
        assert!(rendered.contains("no model preloaded"), "{rendered}");
        assert!(!rendered.contains("model prepared"), "{rendered}");
    }

    #[test]
    fn interactive_event_text_neutralizes_controls_and_bidi() {
        let hostile = "owner/model\u{1b}[31m\u{202e}";
        assert_eq!(clean(hostile), "owner/model�[31m�");
        let event = StartupEvent::LocalSearch {
            repository: hostile.into(),
            requested_quant: Some("Q4_K_M\n\u{2066}".into()),
        };
        let StartupEvent::LocalSearch {
            repository,
            requested_quant,
        } = event
        else {
            unreachable!()
        };
        let rendered = format!(
            "Inspecting local stores for {}:{}",
            clean(&repository),
            clean(requested_quant.as_deref().unwrap())
        );
        assert!(!rendered.contains('\u{1b}'));
        assert!(!rendered.contains('\n'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(!rendered.contains('\u{2066}'));
    }

    #[test]
    fn loading_heartbeats_preserve_counts_and_age_without_claiming_ready() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
            let start = Instant::now();
            let progress = StartupEvent::LoadProgress {
                stage: LoadStage::WeightResidency,
                completed_tensors: 32,
                total_tensors: Some(80),
            };
            ui.observe_event(&progress, start);
            // Duplicate telemetry and heartbeat animation are not progress.
            ui.observe_event(&progress, start + Duration::from_secs(5));
            ui.heartbeat_at(Duration::from_secs(8), start + Duration::from_secs(8))
                .unwrap();
            ui.heartbeat_at(Duration::from_secs(9), start + Duration::from_secs(9))
                .unwrap();
            ui.observe_event(
                &StartupEvent::LoadProgress {
                    stage: LoadStage::WeightResidency,
                    completed_tensors: 64,
                    total_tensors: Some(80),
                },
                start + Duration::from_secs(10),
            );
            ui.heartbeat_at(Duration::from_secs(12), start + Duration::from_secs(12))
                .unwrap();
            ui.observe_event(
                &StartupEvent::LoadProgress {
                    stage: LoadStage::KernelWarmup,
                    completed_tensors: 0,
                    total_tensors: None,
                },
                start + Duration::from_secs(15),
            );
            ui.heartbeat_at(Duration::from_secs(19), start + Duration::from_secs(19))
                .unwrap();
            ui.event(StartupEvent::TextReady { elapsed_ms: 20_000 })
                .unwrap();
        }
        let text = String::from_utf8(output).unwrap();
        let mut lines = text.lines();
        let unchanged = lines.next().unwrap();
        assert!(unchanged.contains("32/80 tensors completed"), "{unchanged}");
        assert!(unchanged.contains("ETA unknown"), "{unchanged}");
        assert!(unchanged.contains("stage elapsed 8s"), "{unchanged}");
        assert!(unchanged.contains("last real update 8s ago"), "{unchanged}");
        let heartbeat = lines.next().unwrap();
        assert!(heartbeat.contains("32/80 tensors completed"), "{heartbeat}");
        assert!(heartbeat.contains("last real update 9s ago"), "{heartbeat}");
        let advanced = lines.next().unwrap();
        assert!(advanced.contains("64/80 tensors completed"), "{advanced}");
        assert!(advanced.contains("stage elapsed 12s"), "{advanced}");
        assert!(advanced.contains("last real update 2s ago"), "{advanced}");
        let warmup = lines.next().unwrap();
        assert!(warmup.contains("warming inference kernels"), "{warmup}");
        assert!(warmup.contains("work unknown"), "{warmup}");
        assert!(warmup.contains("ETA unknown"), "{warmup}");
        assert!(warmup.contains("stage elapsed 4s"), "{warmup}");
        assert!(warmup.contains("last real update 4s ago"), "{warmup}");
        assert!(!text.contains("ready: verified"), "{text}");
    }

    #[test]
    fn file_checks_estimate_from_measured_bytes_and_other_stages_do_not() {
        let mut output = Vec::new();
        let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
        let start = Instant::now();
        let at = |ui: &mut StartupUi<_>, stage, done, seconds| {
            ui.current_event = Some(StartupEvent::LoadProgress {
                stage,
                completed_tensors: done,
                total_tensors: Some(500_000),
            });
            ui.timing_known = true;
            ui.stage_started = start;
            ui.last_real_update = Some(start + Duration::from_secs(seconds));
            ui.file_check_eta()
        };
        let check = LoadStage::ModelVerification;
        assert_eq!(at(&mut ui, check, 0, 5), None);
        assert_eq!(at(&mut ui, check, 1_000, 0), None);
        assert_eq!(at(&mut ui, check, 125_000, 20).as_deref(), Some("about 1m 00s left"));
        assert_eq!(at(&mut ui, LoadStage::WeightResidency, 125_000, 20), None);
    }

    #[test]
    fn malformed_progress_does_not_change_stage_or_restart_progress_age() {
        let mut output = Vec::new();
        {
            let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
            ui.event(StartupEvent::LoadProgress {
                stage: LoadStage::KernelWarmup,
                completed_tensors: 0,
                total_tensors: None,
            })
            .unwrap();
            let phase = ui.current_phase.clone();
            let stage_started = ui.stage_started;
            let last_update = ui.last_real_update;
            ui.event(StartupEvent::LoadProgress {
                stage: LoadStage::CompanionLoad,
                completed_tensors: 20,
                total_tensors: Some(10),
            })
            .unwrap();
            assert_eq!(ui.current_phase, phase);
            assert_eq!(ui.stage_started, stage_started);
            assert_eq!(ui.last_real_update, last_update);
        }
        let text = String::from_utf8(output).unwrap();
        assert!(!text.contains("20/10"), "{text}");
        assert!(!text.contains("DSpark"), "{text}");
    }

    #[test]
    fn direct_presentation_full_or_closed_keeps_latest_stage_and_final_count() {
        let inbox = Arc::new(StartupInbox::default());
        let (wake, receiver) = mpsc::sync_channel(1);
        let publisher = DirectStartupPublisher { inbox: inbox.clone(), wake };
        for completed in 0..=1043 {
            publisher.event(StartupEvent::LoadProgress {
                stage: LoadStage::WeightResidency,
                completed_tensors: completed,
                total_tensors: Some(1043),
            });
        }
        publisher.event(StartupEvent::LoadProgress {
            stage: LoadStage::WeightPreparation,
            completed_tensors: 0,
            total_tensors: None,
        });
        let pending = inbox.pending(0);
        assert!(pending.iter().any(|snapshot| matches!(
            snapshot.event,
            StartupEvent::LoadProgress { completed_tensors: 1043, .. }
        )));
        assert!(matches!(pending.last().unwrap().event,
            StartupEvent::LoadProgress { stage: LoadStage::WeightPreparation, .. }));
        drop(receiver);
        publisher.event(StartupEvent::LoadProgress {
            stage: LoadStage::KernelWarmup,
            completed_tensors: 0,
            total_tensors: None,
        });
        assert!(matches!(inbox.latest().unwrap().event,
            StartupEvent::LoadProgress { stage: LoadStage::KernelWarmup, .. }));
    }

    #[test]
    fn delayed_producer_age_and_counts_remain_visible_at_eighty_columns() {
        let terminal = RecordingTerm { columns: 80, ..RecordingTerm::default() };
        let mut output = Vec::new();
        let mut ui = StartupUi::with_draw_target(
            &mut output, ProgressDrawTarget::term_like(Box::new(terminal.clone())),
        );
        let clock = startup_clock_ms().unwrap();
        ui.snapshot(StartupSnapshot {
            sequence: 1,
            event: StartupEvent::LoadProgress {
                stage: LoadStage::WeightResidency,
                completed_tensors: 1024,
                total_tensors: Some(1043),
            },
            stage_started_ms: Some(clock - 12_000),
            last_real_update_ms: Some(clock - 8_000),
            observed_ms: Some(clock - 8_000),
        }).unwrap();
        let row = ui.bar.as_ref().unwrap();
        row.force_draw();
        let text = terminal.contents();
        let last_row = text.lines().last().unwrap();
        assert!(last_row.contains("last real 8s"), "{text}");
        assert!(last_row.contains("1024/1043"), "{text}");
        assert!(last_row.contains("resident tensors"), "{text}");
        assert!(last_row.contains("ETA unknown"), "{text}");
        assert!(console::measure_text_width(last_row) <= 80, "{last_row}");
        ui.heartbeat(Duration::from_secs(12)).unwrap();
        assert!(ui.bar.as_ref().unwrap().prefix().contains("last real 8s"));
        ui.snapshot(StartupSnapshot {
            sequence: 2,
            event: StartupEvent::LoadProgress {
                stage: LoadStage::KernelWarmup,
                completed_tensors: 0,
                total_tensors: None,
            },
            stage_started_ms: Some(clock - 7_000),
            last_real_update_ms: Some(clock - 7_000),
            observed_ms: Some(clock - 7_000),
        }).unwrap();
        ui.bar.as_ref().unwrap().force_draw();
        let text = terminal.contents();
        let warmup = text.lines().last().unwrap();
        assert!(warmup.contains("last real 7s"), "{text}");
        assert!(warmup.contains("work unknown"), "{text}");
        assert!(warmup.contains("ETA unknown"), "{text}");
        assert!(warmup.contains("kernel warmup"), "{text}");
        assert!(console::measure_text_width(warmup) <= 80, "{warmup}");
    }

    #[cfg(unix)]
    #[test]
    fn direct_startup_eighty_column_pty_preserves_progress_before_handoff() {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        let (mut master, slave) = startup_pty();
        let _observed_slave = slave.try_clone().unwrap();
        let terminal = Arc::new(DirectTerminal {
            enabled: AtomicBool::new(true),
            failed: AtomicBool::new(false),
            serial: Mutex::new(()),
            is_tty: true,
            io: Mutex::new(Some(slave)),
        });
        let mut ui = DirectStartupUi::with_terminal(true, terminal.clone());
        ui.event(StartupEvent::LoadProgress {
            stage: LoadStage::WeightResidency,
            completed_tensors: 1024,
            total_tensors: Some(1043),
        });
        let mut bytes = Vec::new();
        let mut buffer = [0_u8; 4096];
        let deadline = Instant::now() + Duration::from_secs(1);
        while !bytes.windows(b"1024/1043".len()).any(|window| window == b"1024/1043")
            && Instant::now() < deadline
        {
            match master.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => bytes.extend_from_slice(&buffer[..read]),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    let mut fd = libc::pollfd { fd: master.as_raw_fd(), events: libc::POLLIN, revents: 0 };
                    unsafe { libc::poll(&mut fd, 1, 100) };
                }
                Err(error) => panic!("{error}"),
            }
        }
        ui.listener_bound("http://127.0.0.1:9123", true);
        loop {
            match master.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => bytes.extend_from_slice(&buffer[..read]),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
                    || error.raw_os_error() == Some(libc::EIO) => break,
                Err(error) => panic!("{error}"),
            }
        }
        let text = String::from_utf8(bytes).unwrap();
        let rows: Vec<_> = text.split('\r').flat_map(str::lines)
            .filter(|line| line.contains("last real") && line.contains("1024/1043"))
            .collect();
        assert!(!rows.is_empty(), "{text:?}");
        assert!(rows.iter().any(|line| line.contains("ETA unknown")
            && line.contains("resident tensors")), "{text:?}");
        for row in rows {
            assert!(console::measure_text_width(row) <= 80, "{row:?}");
        }
        assert!(text.contains("listener bound"), "{text:?}");
        assert!(!text.contains("verified"), "{text:?}");
        assert!(!terminal.enabled.load(Ordering::Acquire));
    }

    #[cfg(unix)]
    #[test]
    fn startup_finish_retries_clear_and_listener_line_after_pty_pressure() {
        use std::io::Read;
        let (mut master, mut slave) = startup_pty();
        let mut full = false;
        for _ in 0..1024 {
            match slave.write(&[b'x'; 1024]) {
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    full = true;
                    break;
                }
                Err(error) => panic!("{error}"),
            }
        }
        assert!(full, "fixture must fill the actual PTY output queue");
        let _observed_slave = slave.try_clone().unwrap();
        let terminal = Arc::new(DirectTerminal {
            enabled: AtomicBool::new(true),
            failed: AtomicBool::new(false),
            serial: Mutex::new(()),
            is_tty: true,
            io: Mutex::new(Some(slave)),
        });
        let mut ui = DirectStartupUi::with_terminal(true, terminal);
        ui.event(StartupEvent::LoadProgress {
            stage: LoadStage::KernelWarmup,
            completed_tensors: 0,
            total_tensors: None,
        });
        let finished = Arc::new(AtomicBool::new(false));
        let drained = finished.clone();
        let reader = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            let deadline = Instant::now() + Duration::from_secs(1);
            let mut bytes = Vec::new();
            let mut buffer = [0_u8; 4096];
            while Instant::now() < deadline {
                match master.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(read) => bytes.extend_from_slice(&buffer[..read]),
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if drained.load(Ordering::Acquire) { break; }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => panic!("{error}"),
                }
            }
            bytes
        });
        ui.listener_bound("http://127.0.0.1:9123", true);
        finished.store(true, Ordering::Release);
        let text = String::from_utf8(reader.join().unwrap()).unwrap();
        let listener = text.find("listener bound").expect("final line must survive pressure");
        assert!(text[..listener].contains("\r\x1b[2K"), "{text:?}");
        assert!(text[listener..].contains("starting HTTP service"), "{text:?}");
        assert!(!text.contains("verified"), "{text:?}");
    }

    #[cfg(unix)]
    #[test]
    fn startup_tty_reopen_failure_keeps_plain_inherited_output() {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        let (mut master, slave) = startup_pty();
        let terminal = DirectTerminal {
            enabled: AtomicBool::new(true),
            failed: AtomicBool::new(false),
            serial: Mutex::new(()),
            is_tty: true,
            io: Mutex::new(None),
        };
        assert!(!terminal.can_render_interactive());
        let flags = unsafe { libc::fcntl(slave.as_raw_fd(), libc::F_GETFL) } & !libc::O_NONBLOCK;
        assert_eq!(unsafe { libc::fcntl(slave.as_raw_fd(), libc::F_SETFL, flags) }, 0);
        let flags = unsafe { libc::fcntl(slave.as_raw_fd(), libc::F_GETFL) };
        assert_eq!(flags & libc::O_NONBLOCK, 0);
        terminal.write_bytes_to(
            b"fallback startup stage; work unknown; ETA unknown\n", slave.as_raw_fd(),
        ).unwrap();
        let after = unsafe { libc::fcntl(slave.as_raw_fd(), libc::F_GETFL) };
        let mutable_flags = libc::O_NONBLOCK | libc::O_APPEND | libc::O_ASYNC;
        assert_eq!(after & mutable_flags, flags & mutable_flags);
        let mut bytes = [0_u8; 256];
        let read = master.read(&mut bytes).unwrap();
        let text = std::str::from_utf8(&bytes[..read]).unwrap();
        assert!(text.contains("fallback startup stage; work unknown; ETA unknown"), "{text}");
        assert!(!text.contains('\x1b'), "{text}");
    }

    #[cfg(unix)]
    #[test]
    fn startup_closed_inherited_pipe_fails_without_holding_stderr_forever() {
        use std::os::fd::{AsRawFd, FromRawFd};
        let mut pipe = [-1; 2];
        assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
        let reader = unsafe { std::fs::File::from_raw_fd(pipe[0]) };
        let writer = unsafe { std::fs::File::from_raw_fd(pipe[1]) };
        drop(reader);
        let terminal = Arc::new(DirectTerminal {
            enabled: AtomicBool::new(true),
            failed: AtomicBool::new(false),
            serial: Mutex::new(()),
            is_tty: false,
            io: Mutex::new(None),
        });
        let output = terminal.clone();
        let (done, completion) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = output.write_bytes_to(b"startup output\n", writer.as_raw_fd());
            done.send(result).unwrap();
        });
        let result = completion.recv_timeout(Duration::from_secs(1));
        // If the retry regresses, revoke and join before failing so the helper
        // cannot retain the process-wide stderr lock for other tests.
        if result.is_err() {
            terminal.revoke();
        }
        worker.join().unwrap();
        assert!(result.expect("closed pipe must fail promptly").is_err());
        assert!(terminal.failed.load(Ordering::Acquire));
    }

    #[cfg(unix)]
    #[test]
    fn startup_finish_timeout_revokes_a_renderer_that_has_not_acknowledged() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let terminal = Arc::new(DirectTerminal {
            enabled: AtomicBool::new(true),
            failed: AtomicBool::new(false),
            serial: Mutex::new(()),
            is_tty: false,
            io: Mutex::new(Some(file.reopen().unwrap())),
        });
        let (wake, _receiver) = mpsc::sync_channel(1);
        let (_done, finished) = mpsc::sync_channel(1);
        let mut ui = DirectStartupUi {
            publisher: DirectStartupPublisher { inbox: Arc::default(), wake },
            terminal: terminal.clone(),
            finished,
            control: Arc::default(),
        };
        // No completion reply: exercise the bounded timeout, not just the
        // ordinary acknowledgement path. A late renderer must not touch output.
        ui.finish(None);
        terminal.write_bytes(b"late draw after handoff").expect_err("revoked output");
        assert!(std::fs::read(file.path()).unwrap().is_empty());
        assert!(!terminal.enabled.load(Ordering::Acquire));
    }

    #[cfg(unix)]
    #[test]
    fn direct_finish_acknowledges_success_and_error_before_revoking_late_writes() {
        for success in [false, true] {
            let file = tempfile::NamedTempFile::new().unwrap();
            let terminal = Arc::new(DirectTerminal {
                enabled: AtomicBool::new(true),
                failed: AtomicBool::new(false),
                serial: Mutex::new(()),
                is_tty: false,
                io: Mutex::new(Some(file.reopen().unwrap())),
            });
            let mut ui = DirectStartupUi::with_terminal(false, terminal.clone());
            let publisher = ui.publisher();
            ui.event(StartupEvent::TextReady { elapsed_ms: 1 });
            if success {
                ui.listener_bound("http://127.0.0.1:9123", true);
            } else {
                ui.finish(None);
            }
            let before = std::fs::read(file.path()).unwrap();
            assert!(!terminal.enabled.load(Ordering::Acquire));
            assert_eq!(String::from_utf8_lossy(&before).contains("listener bound"), success);
            publisher.event(StartupEvent::HubMetadata { repository: "late/repository".into() });
            terminal.write_bytes(b"late terminal write").expect_err("revoked output");
            drop(ui);
            assert_eq!(std::fs::read(file.path()).unwrap(), before);
        }
    }

    #[test]
    fn verification_of_a_second_file_resets_the_completed_counter() {
        let mut output = Vec::new();
        let mut ui = StartupUi::new(&mut output, false, StartupOutput::Stdout);
        let start = Instant::now();
        ui.observe_event(&StartupEvent::VerifyProgress {
            artifact: "text GGUF".into(), completed_bytes: 100, total_bytes: 100, elapsed_ms: 1000,
        }, start);
        ui.observe_event(&StartupEvent::VerifyStart {
            artifact: "text GGUF".into(), bytes: 20, filename: "second.gguf".into(),
        }, start + Duration::from_secs(1));
        ui.observe_event(&StartupEvent::VerifyProgress {
            artifact: "text GGUF".into(), completed_bytes: 5, total_bytes: 20, elapsed_ms: 1000,
        }, start + Duration::from_secs(2));
        assert_eq!(ui.completed_work, Some(5));
        assert_eq!(ui.last_real_update, Some(start + Duration::from_secs(2)));
    }

    #[test]
    fn automatic_ui_rejects_ci_and_dumb_term() {
        assert!(!interactive_startup_enabled_for(
            true,
            true,
            Some("xterm-256color")
        ));
        assert!(!interactive_startup_enabled_for(true, false, Some("dumb")));
        assert!(interactive_startup_enabled_for(
            true,
            false,
            Some("xterm-256color")
        ));
        assert!(!interactive_startup_enabled_for(
            false,
            false,
            Some("xterm-256color")
        ));
    }
}
