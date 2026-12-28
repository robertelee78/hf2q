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
            current_phase: String::new(),
            current_detail: String::new(),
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
            current_phase: String::new(),
            current_detail: String::new(),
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
            if status.is_empty() {
                writeln!(self.output, "{}", event.render())?;
            } else {
                writeln!(self.output, "{} ({})", event.render(), status.join("; "))?;
            }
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
                        "loading {} `{}` • {}",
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
            _ => self.current_phase.clone(),
        };
    }

    fn activity_status(&self, now: Instant) -> Vec<String> {
        let mut known: Vec<String> = self.file_check_eta().into_iter().collect();
        if self.timing_known {
            known.push(format!(
                "stage elapsed {}",
                format_duration(now.duration_since(self.stage_started))
            ));
        }
        if let Some(last) = self.last_real_update {
            known.push(format!(
                "last real update {} ago",
                format_duration(now.duration_since(last))
            ));
        }
        known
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
        let Some(event) = self.current_event.as_ref() else {
            bar.set_style(spinner_style(self.use_color));
            bar.set_prefix("Still preparing the model");
            bar.set_message(format!(
                "({} so far)",
                format_duration(now.saturating_duration_since(self.started))
            ));
            return;
        };
        let age = self
            .last_real_update
            .map(|last| format!("last real {}s", now.saturating_duration_since(last).as_secs()));
        let stage = self.timing_known.then(|| {
            format!("stage {}s", now.saturating_duration_since(self.stage_started).as_secs())
        });
        let (work, eta, detail) = match event {
            StartupEvent::LoadProgress { stage, completed_tensors, total_tensors } => (
                total_tensors.map(|total| match stage {
                    LoadStage::ModelVerification => stage.amount(*completed_tensors, total),
                    _ => format!("{completed_tensors}/{total}"),
                }),
                self.file_check_eta(),
                stage.compact_label().into(),
            ),
            StartupEvent::HostedDownloadProgress { completed_bytes, total_bytes, estimate, .. } => (
                Some(format!("{}/{}", human_bytes(*completed_bytes), human_bytes(*total_bytes))),
                estimate.eta_seconds.map(
                    |eta| if eta >= MAX_ETA_SECONDS {
                        "ETA >24h".into()
                    } else {
                        format!("ETA {}", format_duration(Duration::from_secs(eta)))
                    },
                ),
                compact_download_status(estimate),
            ),
            StartupEvent::VerifyProgress { completed_bytes, total_bytes, elapsed_ms, .. } => {
                let eta = if *completed_bytes > 0 && *elapsed_ms > 0 {
                    let remaining_ms = u128::from(total_bytes.saturating_sub(*completed_bytes))
                        * u128::from(*elapsed_ms) / u128::from(*completed_bytes);
                    Some(if remaining_ms >= u128::from(MAX_ETA_SECONDS) * 1000 {
                        "ETA >24h".into()
                    } else {
                        format!("ETA {}", format_duration(Duration::from_millis(remaining_ms as u64)))
                    })
                } else { None };
                (Some(format!("{}/{}", human_bytes(*completed_bytes), human_bytes(*total_bytes))), eta, self.current_phase.clone())
            }
            _ => (None, None, self.current_phase.clone()),
        };
        bar.set_style(spinner_style(self.use_color));
        // Essential evidence precedes the only truncatable field. This stays
        // visible at 80 columns even when the stage description is long.
        let known: Vec<String> = [age, stage, work, eta].into_iter().flatten().collect();
        bar.set_prefix(known.join(" | "));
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
        if self.bar.is_some() {
            self.update_live_row(now);
        } else if self.current_event.is_none() {
            writeln!(
                self.output,
                "Still preparing the model ({} so far)",
                format_duration(elapsed)
            )?;
            self.output.flush()?;
        } else {
            let mut status = self.activity_status(now);
            status.push(format!("startup {} elapsed", format_duration(elapsed)));
            writeln!(
                self.output,
                "still {} ({})",
                self.current_detail,
                status.join("; ")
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
