use anyhow::{bail, Context, Result};
use futures::StreamExt;
use serde::de::DeserializeOwned;

use super::endpoint::Endpoint;
use super::sse::{CompletedResponse, SseDecoder, StreamUpdate};
use super::transcript::Transcript;
use super::wire::{ChatRequest, MaxTokensSource, Model, ModelList, RequestOptions, ThinkingMode};

const MAX_AUXILIARY_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Server error codes / SSE sentinels meaning the inference engine is dead
/// and only restarting `hf2q serve` recovers.
pub(super) const ENGINE_STOPPED_CODES: &[&str] = &["engine_failed", "engine_unhealthy"];

/// The message `hf2q chat` prints when the server's engine has stopped.
pub(super) fn engine_stopped_error(detail: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "the server's inference engine stopped; restart `hf2q serve` to recover \
         (server detail: {})",
        compact(detail)
    )
}

/// Describe a non-success chat response. A dead server engine gets restart
/// guidance instead of the raw HTTP status line.
fn chat_http_error(status: reqwest::StatusCode, body: &str) -> anyhow::Error {
    match engine_stopped_detail(body) {
        Some(detail) => engine_stopped_error(&detail),
        None => anyhow::anyhow!("chat endpoint returned HTTP {status}: {}", compact(body)),
    }
}

/// Extract the server message when an OpenAI error body carries an
/// engine-stopped code.
fn engine_stopped_detail(body: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let code = value.pointer("/error/code")?.as_str()?;
    if !ENGINE_STOPPED_CODES.contains(&code) {
        return None;
    }
    Some(
        value
            .pointer("/error/message")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(code)
            .to_owned(),
    )
}

pub(crate) struct ChatClient {
    http: reqwest::Client,
    endpoint: Endpoint,
    model: String,
    transcript: Transcript,
    options: RequestOptions,
    max_tokens_source: MaxTokensSource,
    auth_token: Option<String>,
    hf2q_non_evicting: bool,
}

impl ChatClient {
    pub(crate) fn new(
        endpoint: Endpoint,
        model: String,
        system: Option<String>,
        options: RequestOptions,
        auth_token: Option<String>,
    ) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(5))
            .build()
            .context("build diagnostic chat HTTP client")?;
        let max_tokens_source = if options.max_tokens.is_some() {
            MaxTokensSource::Flag
        } else {
            MaxTokensSource::ServerDefault
        };
        Ok(Self {
            http,
            endpoint,
            model,
            transcript: Transcript::new(system),
            options,
            max_tokens_source,
            auth_token,
            hf2q_non_evicting: false,
        })
    }

    pub(crate) fn http(&self) -> &reqwest::Client {
        &self.http
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    pub(crate) fn thinking(&self) -> ThinkingMode {
        self.options.thinking
    }

    pub(crate) fn set_thinking(&mut self, mode: ThinkingMode) {
        self.options.thinking = mode;
    }

    pub(crate) fn max_tokens(&self) -> Option<usize> {
        self.options.max_tokens
    }

    pub(crate) fn max_tokens_source(&self) -> MaxTokensSource {
        self.max_tokens_source
    }

    /// `None` returns to omitting the field so the server default applies.
    pub(crate) fn set_max_tokens(&mut self, max_tokens: Option<usize>) {
        self.options.max_tokens = max_tokens;
        self.max_tokens_source = if max_tokens.is_some() {
            MaxTokensSource::Command
        } else {
            MaxTokensSource::ServerDefault
        };
    }

    pub(crate) fn set_hf2q_non_evicting(&mut self, enabled: bool) {
        self.hf2q_non_evicting = enabled;
    }

    pub(crate) fn set_model(&mut self, model: String) {
        if self.model != model {
            self.model = model;
            self.transcript.reset();
        }
    }

    pub(crate) fn reset(&mut self) {
        self.transcript.reset();
    }

    pub(crate) async fn send_turn(
        &mut self,
        user: &str,
        mut observe: impl FnMut(StreamUpdate) -> Result<()>,
    ) -> Result<CompletedResponse> {
        let pending = self.transcript.pending(user);
        let request = ChatRequest::new(&self.model, &pending, &self.options);
        let mut builder = self
            .http
            .post(self.endpoint.route("/v1/chat/completions"))
            .json(&request);
        if self.hf2q_non_evicting {
            builder = builder.header(super::control::NON_EVICTING_HEADER, "1");
        }
        if let Some(token) = &self.auth_token {
            builder = builder.bearer_auth(token);
        }
        let response = builder.send().await.context("send chat request")?;
        let status = response.status();
        if !status.is_success() {
            let detail = read_text_bounded(response, "chat error response").await?;
            return Err(chat_http_error(status, &detail));
        }

        let mut decoder = SseDecoder::default();
        let mut bytes = response.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            for update in decoder.push(&chunk.context("read chat SSE stream")?)? {
                observe(update)?;
            }
        }
        let completed = decoder.finish()?;
        self.transcript.commit(user, &completed);
        Ok(completed)
    }
}

pub(crate) async fn fetch_models(
    http: &reqwest::Client,
    endpoint: &Endpoint,
    auth_token: Option<&str>,
) -> Result<Vec<Model>> {
    let mut builder = http.get(endpoint.route("/v1/models"));
    if let Some(token) = auth_token {
        builder = builder.bearer_auth(token);
    }
    let response = builder.send().await.context("query endpoint models")?;
    let status = response.status();
    if !status.is_success() {
        let detail = read_text_bounded(response, "model-list error response").await?;
        bail!(
            "model endpoint returned HTTP {status}: {}",
            compact(&detail)
        );
    }
    let models: ModelList = decode_json_bounded(response, "/v1/models response").await?;
    Ok(models.data)
}

pub(crate) async fn decode_json_bounded<T: DeserializeOwned>(
    response: reqwest::Response,
    label: &str,
) -> Result<T> {
    let bytes = read_bytes_bounded(response, label).await?;
    serde_json::from_slice(&bytes).with_context(|| format!("decode {label}"))
}

pub(crate) async fn read_text_bounded(response: reqwest::Response, label: &str) -> Result<String> {
    let bytes = read_bytes_bounded(response, label).await?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

async fn read_bytes_bounded(response: reqwest::Response, label: &str) -> Result<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_AUXILIARY_RESPONSE_BYTES as u64)
    {
        bail!("{label} exceeded the 4 MiB diagnostic-client limit");
    }
    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("read {label}"))?;
        if body.len().saturating_add(chunk.len()) > MAX_AUXILIARY_RESPONSE_BYTES {
            bail!("{label} exceeded the 4 MiB diagnostic-client limit");
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

fn compact(value: &str) -> String {
    const MAX: usize = 512;
    let one_line = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() <= MAX {
        one_line
    } else {
        format!("{}…", one_line.chars().take(MAX).collect::<String>())
    }
}
