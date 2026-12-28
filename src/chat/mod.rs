mod client;
mod control;
pub(crate) mod endpoint;
mod local;
mod render;
mod sse;
pub(crate) mod startup_ui;
mod transcript;
mod wire;

use std::io::{BufRead, Write};

use anyhow::{bail, Context, Result};

use crate::cli::ChatArgs;

use client::{fetch_models, ChatClient};
use control::{looks_like_hub_model, terminal_safe, Hf2qControl};
use endpoint::{EndpointResolver, EndpointSession};
use local::AutomaticEndpointResolver;
use render::StreamRenderer;
use wire::{Model, RequestOptions, ThinkingMode};

pub(crate) fn cmd_chat(args: ChatArgs, state_root: Option<&std::path::Path>) -> Result<()> {
    if args.target.as_deref() == Some("list") {
        return crate::serve::managed_artifacts::print_inventory(&[]);
    }
    if let Some(target) = args.target.as_deref() {
        if matches!(
            crate::model_spec::parse_model_spec(target)?,
            crate::model_spec::ModelSpec::List
        ) {
            return crate::serve::managed_artifacts::print_inventory(&[]);
        }
    }
    let mut resolver = AutomaticEndpointResolver::new(state_root);
    cmd_chat_with_resolver(args, &mut resolver)
}

/// Injection seam used by the discovery/activation integration lane. The
/// resolver supplies an HTTP-verified endpoint and, only when it launched that
/// endpoint itself, an owned Child handle in the EndpointSession.
pub(crate) fn cmd_chat_with_resolver(
    args: ChatArgs,
    resolver: &mut impl EndpointResolver,
) -> Result<()> {
    // Build the runtime before endpoint resolution can spawn a child. A
    // runtime-construction failure must not create an owned process whose only
    // diagnostic log is then unlinked during Drop.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build diagnostic chat runtime")?;
    let mut session = resolver.resolve(&args)?;
    if args.keep_serving {
        match session.detach() {
            Ok(Some(log_path)) => {
                eprintln!("detached hf2q server log: {}", log_path.display());
            }
            Ok(None) => {}
            Err(error) => return Err(with_failure_diagnostics(error, &mut session)),
        }
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut input = stdin.lock();
    let mut output = stdout.lock();
    runtime.block_on(async {
        let auth_token = std::env::var("HF2Q_AUTH_TOKEN").ok();
        let run_result = run_session(
            args,
            &mut session,
            auth_token.clone(),
            &mut input,
            &mut output,
        )
        .await;
        // Cleanup lives outside run_session so model-probe, client-construction,
        // and terminal I/O failures still stop a server this chat launched.
        let cleanup_http = reqwest::Client::new();
        let shutdown_result = session
            .shutdown_if_owned(&cleanup_http, auth_token.as_deref())
            .await;
        let result = match (run_result, shutdown_result) {
            (Err(run_error), Err(shutdown_error)) => Err(anyhow::anyhow!(
                "{run_error:#}; chat-owned server cleanup also failed: {shutdown_error:#}"
            )),
            (Err(error), Ok(())) => Err(error),
            (Ok(()), Err(error)) => Err(error),
            (Ok(()), Ok(())) => Ok(()),
        };
        match result {
            Ok(()) => Ok(()),
            Err(error) => Err(with_failure_diagnostics(error, &mut session)),
        }
    })
}

fn with_failure_diagnostics(error: anyhow::Error, session: &mut EndpointSession) -> anyhow::Error {
    match session.retain_failure_diagnostics() {
        Ok(Some(diagnostics)) => anyhow::anyhow!(
            "{error:#}\nchat-owned server diagnostic log retained at {} (contents are not printed automatically because the private log may contain sensitive local context)",
            diagnostics.path.display()
        ),
        Ok(None) => error,
        Err(retain_error) => anyhow::anyhow!(
            "{error:#}; additionally failed to retain chat-owned server diagnostics: {retain_error:#}"
        ),
    }
}

async fn run_session(
    args: ChatArgs,
    session: &mut EndpointSession,
    auth_token: Option<String>,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<()> {
    let probe_http = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .build()
        .context("build endpoint probe client")?;
    let control = Hf2qControl::detect(
        &probe_http,
        session.endpoint(),
        auth_token.as_deref(),
        session.expects_hf2q_control(),
    )
    .await?;
    let (mut model, preselected_candidate) = match args.model.clone() {
        Some(model) => (model, None),
        None => {
            choose_initial_model(
                &probe_http,
                session,
                control.as_ref(),
                auth_token.as_deref(),
                args.target.is_some(),
                input,
                output,
            )
            .await?
        }
    };
    if let Some(control) = &control {
        let activated = match preselected_candidate.as_deref() {
            Some(candidate_id) => {
                control
                    .ensure_active(
                        &model,
                        Some(candidate_id),
                        auth_token.as_deref(),
                        input,
                        output,
                    )
                    .await?
            }
            None => {
                activate_diagnostic_model(
                    control,
                    &model,
                    args.quant.map(crate::cli::DiagnosticQuantArg::as_str),
                    args.artifact.as_deref(),
                    auth_token.as_deref(),
                    input,
                    output,
                )
                .await?
            }
        };
        let Some(request_model) = activated else {
            bail!("model switch declined");
        };
        model = request_model;
    } else if args.quant.is_some() || args.artifact.is_some() {
        bail!("--quant and --artifact require an hf2q hosted-GGUF capability endpoint");
    }
    let options = RequestOptions {
        temperature: args.temperature,
        top_p: args.top_p,
        max_tokens: args.max_tokens,
        seed: args.seed,
        reasoning_effort: args.reasoning_effort,
        thinking: ThinkingMode::Auto,
    };
    let mut client = ChatClient::new(
        session.endpoint().clone(),
        model,
        args.system,
        options,
        auth_token.clone(),
    )?;
    client.set_hf2q_non_evicting(control.is_some());

    writeln!(
        output,
        "hf2q diagnostic chat — {} @ {}",
        terminal_safe(client.model()),
        session.endpoint().base_url()
    )?;
    writeln!(
        output,
        "commands: /new /model [id] /thinking auto|on|off /max-tokens [n|default] /status /detach /quit"
    )?;

    interactive_loop(
        &mut client,
        session,
        control.as_ref(),
        auth_token.as_deref(),
        input,
        output,
    )
    .await
}

async fn choose_initial_model(
    http: &reqwest::Client,
    session: &EndpointSession,
    control: Option<&Hf2qControl>,
    auth_token: Option<&str>,
    prefer_single_resident: bool,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<(String, Option<String>)> {
    let mut models = fetch_models(http, session.endpoint(), auth_token).await?;
    if !models.is_empty() {
        models.sort_by_key(|model| (!model.loaded.unwrap_or(false), model.id.clone()));
        let resident = models
            .iter()
            .filter(|model| model.loaded.unwrap_or(false))
            .collect::<Vec<_>>();
        let model = if prefer_single_resident && resident.len() == 1 {
            resident[0].id.clone()
        } else if models.len() == 1 {
            models.remove(0).id
        } else {
            pick_model(&models, input, output)?
        };
        return Ok((model, None));
    }
    if let Some(control) = control {
        if let Some(selected) = control
            .select_initial_local(auth_token, input, output)
            .await?
        {
            return Ok((selected.model, Some(selected.candidate_id)));
        }
    }
    bail!("endpoint advertised no resident, cached, or receipt-backed local models")
}

async fn activate_diagnostic_model(
    control: &Hf2qControl,
    model: &str,
    quant: Option<&str>,
    artifact: Option<&str>,
    auth_token: Option<&str>,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<Option<String>> {
    if looks_like_hub_model(model) {
        if quant.is_none() && artifact.is_none() {
            if let Some(resident) = control.probe_resident(model, auth_token).await? {
                writeln!(output, "model activation: resident")?;
                return Ok(Some(resident));
            }
        }
        let candidate = control
            .select_gguf(model, quant, artifact, auth_token, input, output)
            .await?
            .context("hf2q did not issue activation authority for the selected artifact")?;
        control
            .ensure_active(model, Some(&candidate), auth_token, input, output)
            .await
    } else {
        control
            .ensure_active(model, None, auth_token, input, output)
            .await
    }
}

async fn interactive_loop(
    client: &mut ChatClient,
    session: &mut EndpointSession,
    control: Option<&Hf2qControl>,
    auth_token: Option<&str>,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<()> {
    let mut line = String::new();
    loop {
        write!(output, "> ")?;
        output.flush()?;
        line.clear();
        if input.read_line(&mut line)? == 0 {
            writeln!(output)?;
            return Ok(());
        }
        let value = line.trim();
        if value.is_empty() {
            continue;
        }
        if value.starts_with('/') {
            if handle_command(client, session, control, auth_token, value, input, output).await? {
                return Ok(());
            }
            continue;
        }

        let mut renderer = StreamRenderer::new(output, client.model().to_owned());
        match client
            .send_turn(value, |update| renderer.render(update))
            .await
        {
            Ok(response) => {
                renderer.complete(&response)?;
                if let Some(note) = length_limit_note(&response.finish_reason, client.max_tokens())
                {
                    writeln!(output, "{note}")?;
                }
                if let Some(control) = control {
                    control.write_runtime_status(auth_token, output).await?;
                }
            }
            Err(error) => renderer.fail(&error)?,
        }
    }
}

/// Returns true when the caller should leave the chat loop.
async fn handle_command(
    client: &mut ChatClient,
    session: &mut EndpointSession,
    control: Option<&Hf2qControl>,
    auth_token: Option<&str>,
    command: &str,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<bool> {
    let mut words = command.split_whitespace();
    match words.next().unwrap_or_default() {
        "/quit" => Ok(true),
        "/new" => {
            client.reset();
            writeln!(output, "context cleared")?;
            Ok(false)
        }
        "/detach" => {
            if let Some(log_path) = session.detach()? {
                writeln!(
                    output,
                    "detached; the chat-owned server will keep serving (log: {})",
                    log_path.display()
                )?;
            } else {
                writeln!(
                    output,
                    "endpoint is external; chat never owned its lifecycle"
                )?;
            }
            Ok(false)
        }
        "/status" => {
            let lifecycle = if !session.is_owned() {
                "external"
            } else if session.is_detached() {
                "owned, detached"
            } else {
                "owned, stops on exit"
            };
            writeln!(
                output,
                "model={} url={} thinking={} lifecycle={}",
                terminal_safe(client.model()),
                session.endpoint().base_url(),
                client.thinking().as_str(),
                lifecycle
            )?;
            writeln!(output, "{}", describe_max_tokens(client))?;
            if let Some(control) = control {
                control.write_runtime_status(auth_token, output).await?;
            }
            Ok(false)
        }
        "/thinking" => {
            let Some(mode) = words.next().and_then(ThinkingMode::parse) else {
                writeln!(output, "usage: /thinking auto|on|off")?;
                return Ok(false);
            };
            if words.next().is_some() {
                writeln!(output, "usage: /thinking auto|on|off")?;
                return Ok(false);
            }
            client.set_thinking(mode);
            writeln!(output, "thinking={}", mode.as_str())?;
            Ok(false)
        }
        "/max-tokens" => {
            match parse_max_tokens_command(words.next(), words.next().is_some()) {
                MaxTokensCommand::Show => writeln!(output, "{}", describe_max_tokens(client))?,
                MaxTokensCommand::Set(value) => {
                    client.set_max_tokens(value);
                    writeln!(output, "{}", describe_max_tokens(client))?;
                }
                MaxTokensCommand::Invalid(message) => writeln!(output, "{message}")?,
            }
            Ok(false)
        }
        "/model" => {
            let (mut model, preselected_candidate) = if let Some(model) = words.next() {
                if words.next().is_some() {
                    writeln!(output, "usage: /model [id]")?;
                    return Ok(false);
                }
                (model.to_owned(), None)
            } else {
                choose_initial_model(
                    client.http(),
                    session,
                    control,
                    auth_token,
                    false,
                    input,
                    output,
                )
                .await?
            };
            if let Some(control) = control {
                let activated = match preselected_candidate.as_deref() {
                    Some(candidate_id) => {
                        control
                            .ensure_active(&model, Some(candidate_id), auth_token, input, output)
                            .await?
                    }
                    None => {
                        activate_diagnostic_model(
                            control, &model, None, None, auth_token, input, output,
                        )
                        .await?
                    }
                };
                let Some(request_model) = activated else {
                    writeln!(output, "model unchanged")?;
                    return Ok(false);
                };
                model = request_model;
            }
            client.set_model(model);
            writeln!(
                output,
                "model={} (context cleared)",
                terminal_safe(client.model())
            )?;
            Ok(false)
        }
        other => {
            writeln!(output, "unknown command: {other}")?;
            Ok(false)
        }
    }
}

/// Upper bound accepted by `/max-tokens`; larger values are almost certainly
/// typos and would only be clamped or rejected by the server.
const MAX_TOKENS_COMMAND_LIMIT: usize = 1_000_000;

const MAX_TOKENS_USAGE: &str = "usage: /max-tokens [n|default] (n from 1 to 1000000)";

#[derive(Debug, PartialEq, Eq)]
enum MaxTokensCommand {
    /// Bare `/max-tokens`: print the current value.
    Show,
    /// `Some(n)` sends `max_tokens = n`; `None` (`default`) omits the field.
    Set(Option<usize>),
    /// Rejected input; state is unchanged.
    Invalid(String),
}

fn parse_max_tokens_command(argument: Option<&str>, extra: bool) -> MaxTokensCommand {
    if extra {
        return MaxTokensCommand::Invalid(MAX_TOKENS_USAGE.to_owned());
    }
    let Some(argument) = argument else {
        return MaxTokensCommand::Show;
    };
    if argument == "default" {
        return MaxTokensCommand::Set(None);
    }
    match argument.parse::<usize>() {
        Ok(value) if (1..=MAX_TOKENS_COMMAND_LIMIT).contains(&value) => {
            MaxTokensCommand::Set(Some(value))
        }
        Ok(_) => MaxTokensCommand::Invalid(format!(
            "invalid max tokens {argument}: must be from 1 to {MAX_TOKENS_COMMAND_LIMIT}; {MAX_TOKENS_USAGE}"
        )),
        Err(_) => MaxTokensCommand::Invalid(format!(
            "invalid max tokens {}: not a number; {MAX_TOKENS_USAGE}",
            terminal_safe(argument)
        )),
    }
}

fn describe_max_tokens(client: &ChatClient) -> String {
    format_max_tokens(client.max_tokens(), client.max_tokens_source())
}

fn format_max_tokens(max_tokens: Option<usize>, source: wire::MaxTokensSource) -> String {
    match max_tokens {
        Some(value) => format!("max_tokens={value} ({})", source.describe()),
        None => format!("max_tokens=omitted ({})", source.describe()),
    }
}

fn length_limit_note(finish_reason: &str, max_tokens: Option<usize>) -> Option<String> {
    if finish_reason != "length" {
        return None;
    }
    Some(match max_tokens {
        Some(limit) => {
            format!("reply stopped at the {limit}-token limit; raise it with /max-tokens <n>")
        }
        None => "reply stopped at the server limit; raise it with /max-tokens <n>".to_owned(),
    })
}

fn pick_model(
    models: &[Model],
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<String> {
    writeln!(output, "available models:")?;
    for (index, model) in models.iter().enumerate() {
        let state = if model.loaded.unwrap_or(false) {
            " [loaded]"
        } else {
            ""
        };
        writeln!(
            output,
            "  {}. {}{}",
            index + 1,
            terminal_safe(&model.id),
            state
        )?;
    }
    write!(output, "model> ")?;
    output.flush()?;
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        bail!("input ended before a model was selected");
    }
    let index: usize = line
        .trim()
        .parse()
        .context("model selection must be a number")?;
    models
        .get(
            index
                .checked_sub(1)
                .context("model selection starts at 1")?,
        )
        .map(|model| model.id.clone())
        .context("model selection is out of range")
}
