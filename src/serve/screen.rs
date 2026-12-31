//! What a person sees from `hf2q serve`, the same for every model: a progress
//! row while it loads, what it offers, then the live screen. A model family
//! brings only its facts; it never decides whether there is a screen.
use super::*;

/// From the start of loading until the server listens.
pub(super) struct Screen {
    // Declared first, so on an error the row ends before the logs are shown.
    pub(super) startup: Option<DirectStartupUi>,
    logs: Option<operator_ui::StartupLogGuard>,
    mode: cli::OperatorUiArg,
    text_logs: bool,
    quiet: bool,
    started: std::time::Instant,
}

/// The head of the live screen.
pub(super) struct Live {
    pub(super) model: String,
    pub(super) family: String,
    pub(super) offer: String,
}

/// Kept for as long as the server runs.
pub(super) struct Serving {
    _live: Option<operator_ui::OperatorUiGuard>,
    _discovery: Option<discovery::LocalServiceRegistration>,
}

impl Screen {
    pub(super) fn begin(args: &cli::ServeArgs, log_format: cli::LogFormat, target: Option<&str>) -> Self {
        let text_logs = matches!(log_format, cli::LogFormat::Text);
        let terminal = (!args.quiet && text_logs).then(|| std::sync::Arc::new(DirectTerminal::new()));
        let interactive = interactive_startup_enabled(
            terminal.as_ref().is_some_and(|terminal| terminal.can_render_interactive()),
        );
        // Decide before capturing logs whether there is a live row.
        let logs = interactive.then(operator_ui::begin_startup_log_capture);
        let startup = terminal.map(|terminal| DirectStartupUi::with_terminal(interactive, terminal));
        if let Some(ui) = &startup {
            ui.announce_direct(target);
        }
        Self { startup, logs, mode: if args.quiet && args.operator_ui == cli::OperatorUiArg::Auto {
                cli::OperatorUiArg::Plain
            } else {
                args.operator_ui
            }, text_logs, quiet: args.quiet, started: std::time::Instant::now() }
    }

    /// The listener is bound. What this model offers and its address stay in
    /// the terminal above the live screen.
    pub(super) async fn listening(
        mut self,
        listener: &tokio::net::TcpListener,
        live: Live,
    ) -> Result<Serving> {
        let address = listener.local_addr().context("reading bound hf2q HTTP address")?;
        tracing::info!(addr = %address, "hf2q HTTP server listening");
        let discovery = if discovery::is_supported() {
            match discovery::register_bound_listener(listener).await {
                Ok(registration) => {
                    tracing::info!(
                        service = registration.service_name(),
                        port = registration.port(),
                        "hf2q LocalOnly discovery registered"
                    );
                    Some(registration)
                }
                Err(error) => {
                    tracing::warn!(%error, port = address.port(),
                        "hf2q LocalOnly discovery unavailable; HTTP serving continues");
                    None
                }
            }
        } else {
            None
        };
        let endpoint = format!("http://{address}");
        // Ends the loading row.
        drop(self.startup.take());
        if let Some(mut logs) = self.logs.take() {
            let _ = logs.finish();
        }
        if !self.quiet && self.text_logs {
            let text = format!("\n{}\n{}\nReady: {endpoint}/v1  ·  started in {}s\n\n",
                live.model, live.offer, self.started.elapsed().as_secs());
            // Nobody has to read this for the server to run.
            let writer = std::thread::Builder::new().spawn(move || {
                let _ = std::io::Write::write_all(&mut std::io::stderr(), text.as_bytes());
            });
            let started = std::time::Instant::now();
            while writer.as_ref().is_ok_and(|writer| !writer.is_finished())
                && started.elapsed() < std::time::Duration::from_millis(250) {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        }
        let Live { model, family, offer } = live;
        let live = match operator_ui::start(self.mode, self.text_logs, model, family, endpoint, offer) {
            Err(error) if self.mode == cli::OperatorUiArg::Auto => {
                tracing::warn!(%error, "the live screen is not available");
                None
            }
            live => live?,
        };
        Ok(Serving { _live: live, _discovery: discovery })
    }
}

/// Mark the live screen ready once the server really answers.
pub(super) fn ready_when_healthy(address: std::net::SocketAddr, auth_token: Option<String>) {
    tokio::spawn(async move {
        match await_direct_http_health(address, auth_token.as_deref()).await {
            Ok(()) => operator_ui::http_ready(),
            Err(error) => tracing::warn!(%error, "HTTP readiness was not observed"),
        }
    });
}
