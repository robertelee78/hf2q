//! Private E6 wire-to-KV witness. Disabled outside explicit operator runs.
//! One retained, exclusively-created descriptor; no token data in normal logs.
use super::engine::{Engine, LoadedArch, SamplingParams};
use super::sse::GenerationEvent;
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};
use tokio::sync::mpsc;

mod f5;
pub(in crate::serve::api) use f5::{F5Counters, F5Response, F5};

#[derive(Debug, thiserror::Error)]
#[error("V4.1 completion evidence failed after output finalization: {0}")]
pub(in crate::serve::api) struct CompletionFailure(#[source] pub anyhow::Error);

static OUTPUT: LazyLock<Result<Option<Mutex<File>>>> = LazyLock::new(open);
// E6 deliberately replays unary requests outside its stream ledger.
static UNARY: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("HF2Q_DEEPSEEK_OMP_TRACE_UNARY").as_deref() == Some("1".as_ref()));

fn open() -> Result<Option<Mutex<File>>> {
    let Some(path) = std::env::var_os("HF2Q_DEEPSEEK_OMP_TRACE") else {
        return Ok(None);
    };
    let path = PathBuf::from(path);
    ensure!(path.is_absolute(), "expected absolute trace path");
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let parent = path
            .parent()
            .context("missing trace directory")?
            .symlink_metadata()?;
        ensure!(
            parent.is_dir() && parent.permissions().mode() & 0o077 == 0,
            "expected private trace directory"
        );
        options.mode(0o600);
    }
    Ok(Some(Mutex::new(
        options.create_new(true).write(true).open(path)?,
    )))
}

#[derive(Debug, Default)]
struct Restore {
    count: usize,
    digest: String,
    action: &'static str,
    complete: bool,
    terminal_published: bool,
}

#[derive(Debug)]
pub(crate) struct Witness {
    output: &'static Mutex<File>,
    response_id: String,
    fingerprint: String,
    events: Option<mpsc::Sender<GenerationEvent>>,
    restore: Mutex<Restore>,
}

#[derive(Serialize)]
struct Completion<'a> {
    event: &'static str,
    response_id: &'a str,
    prompt_token_ids: &'a [u32],
    committed_token_ids: &'a [u32],
    cached_tokens: usize,
    cache_action: &'static str,
    restored_sha256: &'a str,
    fingerprint: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    f5: Option<F5<'a>>,
}

pub(super) fn start(
    engine: &Engine,
    params: &SamplingParams,
    effort: impl std::fmt::Debug,
    id: &str,
    events: Option<&mpsc::Sender<GenerationEvent>>,
) -> Result<Option<Arc<Witness>>> {
    match engine.arch() {
        LoadedArch::Deepseek4 | LoadedArch::Deepseek41 if events.is_some() => {}
        LoadedArch::Deepseek41 if *UNARY => {}
        _ => return Ok(None),
    }
    let Some(output) = OUTPUT
        .as_ref()
        .map_err(|e| anyhow::anyhow!("cannot create private E6 trace: {e}"))?
    else {
        return Ok(None);
    };
    // The engine is immutable for the lifetime of the tokenizer. Bind this
    // process-local incarnation as well as the effective rendering controls.
    let identity = format!(
        "{:?}",
        (
            engine.model_id(),
            engine.quant_type(),
            engine.arch(),
            engine.mode(),
            engine.context_length(),
            engine.chat_template(),
            format_args!("{:p}", engine.tokenizer()),
            effort,
            params.reasoning_forced_open,
            &params.v41_options,
            &params.pictures
        )
    );
    Ok(Some(Arc::new(Witness {
        output,
        response_id: id.to_owned(),
        fingerprint: hex::encode(Sha256::digest(identity)),
        events: events.cloned(),
        restore: Mutex::default(),
    })))
}

pub(super) fn action(
    source: crate::inference::models::deepseek4::cache::flash1017::prefix::PrefixSource,
) -> &'static str {
    use crate::inference::models::deepseek4::cache::flash1017::prefix::PrefixSource;
    match source {
        PrefixSource::Cold => "reset",
        PrefixSource::Live => "live",
        PrefixSource::Recovery
        | PrefixSource::EncoderCut
        | PrefixSource::Point
        | PrefixSource::Prompt
        | PrefixSource::Kept
        | PrefixSource::Shared
        | PrefixSource::Disk => "recovery-anchor",
    }
}

impl Witness {
    pub(super) fn terminal_published(&self) {
        self.restore.lock().expect("E6 restore lock").terminal_published = true;
    }

    pub(super) fn set_action(&self, action: &'static str) {
        self.restore.lock().expect("E6 restore lock").action = action;
    }
    fn emit(&self, value: impl Serialize) -> Result<()> {
        let mut line = serde_json::to_vec(&value)?;
        line.push(b'\n');
        self.output
            .lock()
            .expect("E6 output lock")
            .write_all(&line)?;
        Ok(())
    }

    pub(super) fn restored(&self, ledger: &[u32], action: &'static str) {
        let mut state = self.restore.lock().expect("E6 restore lock");
        state.action = action.strip_prefix("grow-").unwrap_or(action);
        state.count = ledger.len();
        let mut hash = Sha256::new();
        for token in ledger {
            hash.update(token.to_le_bytes());
        }
        state.digest = hex::encode(hash.finalize());
    }

    pub(super) fn prefill(&self, cursor: usize, prompt: usize) {
        let cached = self.restore.lock().expect("E6 restore lock").count;
        if let Err(error) = self.emit(
            serde_json::json!({"event":"prefill", "response_id":self.response_id,
            "cached_tokens":cached,"processed_tokens":cursor,"prompt_tokens":prompt}),
        ) {
            tracing::error!(%error,"E6 prefill witness failed");
        }
    }

    pub(super) fn complete(&self, prompt: &[u32], ledger: &[u32], cached: usize) -> Result<()> {
        self.complete_response(prompt, ledger, cached, None)
    }

    pub(super) fn complete_f5(
        &self,
        prompt: &[u32],
        ledger: &[u32],
        cached: usize,
        f5: F5<'_>,
    ) -> Result<()> {
        self.complete_response(prompt, ledger, cached, Some(f5))
    }

    fn complete_response(
        &self,
        prompt: &[u32],
        ledger: &[u32],
        cached: usize,
        f5: Option<F5<'_>>,
    ) -> Result<()> {
        let mut state = self.restore.lock().expect("E6 restore lock");
        ensure!(
            !state.complete
                && !state.digest.is_empty()
                && cached == state.count
                && ledger.starts_with(prompt),
            "E6 cache witness does not match the committed request"
        );
        self.emit(Completion {
            event: "complete",
            response_id: &self.response_id,
            prompt_token_ids: prompt,
            committed_token_ids: ledger,
            cached_tokens: cached,
            cache_action: state.action,
            restored_sha256: &state.digest,
            fingerprint: &self.fingerprint,
            f5,
        })?;
        state.complete = true;
        Ok(())
    }
}

impl Drop for Witness {
    fn drop(&mut self) {
        if self.events.as_ref().is_some_and(mpsc::Sender::is_closed)
            && !self.restore.get_mut().expect("E6 restore lock").complete
            && !self.restore.get_mut().expect("E6 restore lock").terminal_published
        {
            if let Err(error) =
                self.emit(serde_json::json!({"event":"cancelled", "response_id":self.response_id}))
            {
                tracing::error!(%error,"E6 cancellation witness failed");
            }
        }
    }
}
