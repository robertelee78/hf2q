use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::mpsc;

use crate::serve::api::engine::{
    is_fatal_command_buffer_error, validate_grammar_terminal, SamplingParams, SerialStreamEnd,
    SerialStreamResult,
};
use crate::serve::api::engine_supervisor::EngineSupervisor;
use crate::serve::api::grammar::GrammarRuntime;
use crate::serve::api::registry::{
    self, ModelRegistration, ReasoningSplitter, SplitSlot, ToolCallEvent, ToolCallSplitter,
};
use crate::serve::api::sse::{DeltaKind, GenerationEvent, StreamStats};
use crate::serve::api::token_text::without_written;

use super::live_calls::{LiveCalls, Piece};
use super::progress::RequestProgress;
use super::sampling::{
    accepted_single_tool_call_is_terminal, decode_token_limit, grammar_runtime, sample,
    sampler_config,
};
use super::{release_completed_prefill_scratch, Deepseek4LoadedModel, RequestScratchGuard};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CancellationCacheRecovery {
    RestoredAnchor,
    ResetCold,
}

fn finish_cancellation_cache_recovery(
    supervisor: &EngineSupervisor,
    recovery: Result<()>,
    reset_after_failure: impl FnOnce() -> Result<()>,
) -> Result<CancellationCacheRecovery> {
    match recovery {
        Ok(()) => Ok(CancellationCacheRecovery::RestoredAnchor),
        Err(recovery_error) => match reset_after_failure() {
            Ok(()) => {
                tracing::warn!(
                    error = %format!("{recovery_error:#}"),
                    "DeepSeek-V4 cancellation rollback failed; cache reset cold"
                );
                Ok(CancellationCacheRecovery::ResetCold)
            }
            Err(reset_error) => {
                supervisor.poison_now("deepseek4-serial-cancellation-recovery-failed");
                Err(anyhow::anyhow!(
                    "rollback DeepSeek-V4 stream after client cancellation failed: \
                     {recovery_error:#}; mandatory cold reset also failed: {reset_error:#}"
                ))
            }
        },
    }
}

fn send_visible(
    events: &mpsc::Sender<GenerationEvent>,
    event: GenerationEvent,
    request_started: Instant,
    first_visible_at: &mut Option<Duration>,
) -> Result<()> {
    events
        .blocking_send(event)
        .map_err(|_| anyhow::anyhow!("DeepSeek-V4 SSE client disconnected"))?;
    first_visible_at.get_or_insert_with(|| request_started.elapsed());
    Ok(())
}

fn emit_or_buffer_content(
    mut text: String,
    pending_whitespace: &mut Option<String>,
    registration: Option<&ModelRegistration>,
    events: &mpsc::Sender<GenerationEvent>,
    request_started: Instant,
    first_visible_at: &mut Option<Duration>,
) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    if let Some(held) = pending_whitespace {
        if text.trim().is_empty() {
            held.push_str(&text);
            return Ok(());
        }
        if !held.is_empty() {
            held.push_str(&text);
            text = std::mem::take(held);
        }
        // A pure tool turn has no content. Once Flash-1017 emits prose,
        // the splitter removes only the native separator; all remaining
        // whitespace belongs to that prose, even in a separate delta.
        if registration.is_some_and(|reg| reg.family == registry::DEEPSEEK41.family) {
            *pending_whitespace = None;
        }
    }
    send_visible(
        events,
        GenerationEvent::Delta {
            kind: DeltaKind::Content,
            text,
        },
        request_started,
        first_visible_at,
    )
}

/// The open tool block, and what of it has already been shown.
struct ToolBody {
    text: String,
    live: Option<LiveCalls>,
}

impl ToolBody {
    fn new(registration: Option<&ModelRegistration>) -> Self {
        Self {
            text: String::new(),
            live: registration
                .filter(|registration| registration.family == registry::DEEPSEEK41.family)
                .map(|_| LiveCalls::default()),
        }
    }

    fn clear(&mut self) {
        self.text.clear();
        if let Some(live) = self.live.as_mut() {
            *live = LiveCalls::default();
        }
    }
}

/// `first_index` is the reply-wide index of the block's first call.
fn live_event(piece: Piece, first_index: usize) -> GenerationEvent {
    match piece {
        Piece::Name(position, name) => GenerationEvent::ToolCallDelta {
            index: first_index + position,
            id: Some(crate::serve::api::tool_call_id::next_tool_call_id()),
            call_type: Some("function".into()),
            name: Some(name),
            arguments: Some(String::new()),
        },
        Piece::Arguments(position, text) => GenerationEvent::ToolCallDelta {
            index: first_index + position,
            id: None,
            call_type: None,
            name: None,
            arguments: Some(text),
        },
    }
}

fn emit_tool_block(
    registration: &ModelRegistration,
    body: &mut ToolBody,
    events: &mpsc::Sender<GenerationEvent>,
    next_index: &mut usize,
    request_started: Instant,
    first_visible_at: &mut Option<Duration>,
) -> Result<bool> {
    let calls = registry::parse_tool_call_bodies(registration, &body.text).with_context(|| {
        let body = without_written(body.text.clone());
        format!("parse DeepSeek-V4 DSML tool call block: body={body:?}")
    })?;
    if let Some(live) = body.live.as_ref() {
        anyhow::ensure!(
            live.matches(&calls),
            "streamed DeepSeek-V4.1 tool call differs from the finished one"
        );
        *next_index += calls.len();
        body.clear();
        return Ok(*next_index > 0);
    }
    for call in calls {
        let index = *next_index;
        let id = crate::serve::api::tool_call_id::next_tool_call_id();
        send_visible(
            events,
            GenerationEvent::ToolCallDelta {
                index,
                id: Some(id),
                call_type: Some("function".into()),
                name: Some(call.name),
                arguments: Some(call.arguments_json),
            },
            request_started,
            first_visible_at,
        )?;
        *next_index += 1;
    }
    body.clear();
    Ok(*next_index > 0)
}

fn trigger_tool_grammar_on_raw_marker(
    decoded: &str,
    runtime: &mut Option<GrammarRuntime>,
    registration: Option<&ModelRegistration>,
) -> Result<()> {
    let Some(runtime) = runtime
        .as_mut()
        .filter(|runtime| runtime.is_awaiting_trigger())
    else {
        return Ok(());
    };
    let Some(open) = registration.and_then(|registration| registration.tool_open) else {
        return Ok(());
    };
    let Some(position) = decoded.rfind(open) else {
        return Ok(());
    };

    runtime.trigger();
    let suffix = &decoded[position + open.len()..];
    anyhow::ensure!(
        suffix.is_empty() || runtime.accept_bytes(suffix.as_bytes()),
        "DeepSeek-V4 tool grammar rejected bytes decoded with its open marker"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn route_tool_content(
    text: String,
    tools: &mut Option<ToolCallSplitter>,
    body: &mut ToolBody,
    pending_whitespace: &mut Option<String>,
    index: &mut usize,
    saw: &mut bool,
    runtime: &mut Option<GrammarRuntime>,
    registration: Option<&ModelRegistration>,
    events: &mpsc::Sender<GenerationEvent>,
    request_started: Instant,
    first_visible_at: &mut Option<Duration>,
) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    let Some(splitter) = tools.as_mut() else {
        send_visible(
            events,
            GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text,
            },
            request_started,
            first_visible_at,
        )?;
        return Ok(());
    };
    for event in splitter.feed(&text) {
        match event {
            ToolCallEvent::Content(text) => emit_or_buffer_content(
                text,
                pending_whitespace,
                registration,
                events,
                request_started,
                first_visible_at,
            )?,
            ToolCallEvent::ToolCallOpen => {
                // DSML commonly begins with formatting newlines. They are not
                // semantic assistant content on a pure tool turn and OpenAI-
                // compatible clients expect content to be null/empty.
                if let Some(held) = pending_whitespace {
                    held.clear();
                }
                body.clear();
                if let Some(runtime) = runtime.as_mut() {
                    runtime.trigger();
                }
            }
            ToolCallEvent::ToolCallText(text) => {
                body.text.push_str(&text);
                if let Some(live) = body.live.as_mut() {
                    for piece in live.feed(&text) {
                        let event = live_event(piece, *index);
                        send_visible(events, event, request_started, first_visible_at)?;
                    }
                }
            }
            ToolCallEvent::ToolCallClose => {
                let registration =
                    registration.context("DeepSeek-V4 tool splitter lacks registration")?;
                *saw |= emit_tool_block(
                    registration,
                    body,
                    events,
                    index,
                    request_started,
                    first_visible_at,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn route_stream_fragment(
    fragment: &str,
    reasoning: &mut Option<ReasoningSplitter>,
    tools: &mut Option<ToolCallSplitter>,
    body: &mut ToolBody,
    pending_whitespace: &mut Option<String>,
    index: &mut usize,
    saw: &mut bool,
    runtime: &mut Option<GrammarRuntime>,
    registration: Option<&ModelRegistration>,
    events: &mpsc::Sender<GenerationEvent>,
    request_started: Instant,
    first_visible_at: &mut Option<Duration>,
) -> Result<()> {
    if let Some(splitter) = reasoning.as_mut() {
        for (slot, text) in splitter.feed(fragment) {
            match slot {
                SplitSlot::Reasoning => send_visible(
                    events,
                    GenerationEvent::Delta {
                        kind: DeltaKind::Reasoning,
                        text,
                    },
                    request_started,
                    first_visible_at,
                )?,
                SplitSlot::Content => route_tool_content(
                    text,
                    tools,
                    body,
                    pending_whitespace,
                    index,
                    saw,
                    runtime,
                    registration,
                    events,
                    request_started,
                    first_visible_at,
                )?,
            }
        }
    } else {
        route_tool_content(
            fragment.to_string(),
            tools,
            body,
            pending_whitespace,
            index,
            saw,
            runtime,
            registration,
            events,
            request_started,
            first_visible_at,
        )?;
    }
    Ok(())
}

/// Per-request DeepSeek stream protocol state, separated from the verifier
/// loop so SlotAware can interleave several generations without losing DSML
/// tool-call framing, reasoning boundaries, or semantic-TTFT accounting.
pub(in crate::serve::api) struct StreamRouter {
    reasoning: Option<ReasoningSplitter>,
    tools: Option<ToolCallSplitter>,
    tool_body: ToolBody,
    pending_content_whitespace: Option<String>,
    tool_index: usize,
    saw_tool: bool,
    request_started: Instant,
    first_visible_at: Option<Duration>,
}

impl StreamRouter {
    pub(in crate::serve::api) fn new(
        registration: Option<&ModelRegistration>,
        reasoning_forced_open: bool,
        request_started: Instant,
    ) -> Self {
        Self {
            reasoning: registration.and_then(|registration| {
                registry::make_reasoning_splitter(registration, reasoning_forced_open)
            }),
            tools: registration.and_then(ToolCallSplitter::from_registration),
            tool_body: ToolBody::new(registration),
            pending_content_whitespace: Some(String::new()),
            tool_index: 0,
            saw_tool: false,
            request_started,
            first_visible_at: None,
        }
    }

    pub(in crate::serve::api) fn push(
        &mut self,
        fragment: &str,
        decoded_running: &str,
        runtime: &mut Option<GrammarRuntime>,
        registration: Option<&ModelRegistration>,
        events: &mpsc::Sender<GenerationEvent>,
    ) -> Result<()> {
        trigger_tool_grammar_on_raw_marker(decoded_running, runtime, registration)?;
        if fragment.is_empty() {
            return Ok(());
        }
        route_stream_fragment(
            fragment,
            &mut self.reasoning,
            &mut self.tools,
            &mut self.tool_body,
            &mut self.pending_content_whitespace,
            &mut self.tool_index,
            &mut self.saw_tool,
            runtime,
            registration,
            events,
            self.request_started,
            &mut self.first_visible_at,
        )
    }

    pub(in crate::serve::api) fn finish(
        &mut self,
        runtime: &mut Option<GrammarRuntime>,
        registration: Option<&ModelRegistration>,
        events: &mpsc::Sender<GenerationEvent>,
    ) -> Result<bool> {
        self.finish_with_length_cut(runtime, registration, events, false)
    }

    pub(in crate::serve::api) fn finish_with_length_cut(
        &mut self,
        runtime: &mut Option<GrammarRuntime>,
        registration: Option<&ModelRegistration>,
        events: &mpsc::Sender<GenerationEvent>,
        length_cut: bool,
    ) -> Result<bool> {
        if let Some(splitter) = self.reasoning.as_mut() {
            if let Some((slot, text)) = splitter.finish() {
                match slot {
                    SplitSlot::Reasoning => send_visible(
                        events,
                        GenerationEvent::Delta {
                            kind: DeltaKind::Reasoning,
                            text,
                        },
                        self.request_started,
                        &mut self.first_visible_at,
                    )?,
                    SplitSlot::Content => route_tool_content(
                        text,
                        &mut self.tools,
                        &mut self.tool_body,
                        &mut self.pending_content_whitespace,
                        &mut self.tool_index,
                        &mut self.saw_tool,
                        runtime,
                        registration,
                        events,
                        self.request_started,
                        &mut self.first_visible_at,
                    )?,
                }
            }
        }
        if let Some(splitter) = self.tools.as_mut() {
            // A complete parameter delimiter can leave no buffered tail
            // even though the outer calls block is still unfinished.
            if splitter.in_tool_call() {
                if !length_cut {
                    anyhow::bail!("DeepSeek-V4 generation ended inside a DSML tool block");
                }
            } else if let Some(ToolCallEvent::Content(text)) = splitter.finish() {
                emit_or_buffer_content(
                    text,
                    &mut self.pending_content_whitespace,
                    registration,
                    events,
                    self.request_started,
                    &mut self.first_visible_at,
                )?;
            }
        }
        if let Some(text) = self
            .pending_content_whitespace
            .take()
            .filter(|text| !self.saw_tool && !text.is_empty())
        {
            send_visible(
                events,
                GenerationEvent::Delta {
                    kind: DeltaKind::Content,
                    text,
                },
                self.request_started,
                &mut self.first_visible_at,
            )?;
        }
        Ok(self.saw_tool)
    }

    pub(in crate::serve::api) fn first_visible_at(&self) -> Option<Duration> {
        self.first_visible_at
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::serve::api) fn generate_stream(
    loaded: &mut Deepseek4LoadedModel,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    events: &mpsc::Sender<GenerationEvent>,
    registration: Option<&ModelRegistration>,
    cancellation_counter: Option<&AtomicU64>,
    supervisor: &EngineSupervisor,
) -> SerialStreamResult {
    let scratch_guard = RequestScratchGuard::new();
    let mut progress = RequestProgress::start("stream", prompt_tokens.len(), params.max_tokens);
    progress.trace = params.omp_trace.clone();
    let run = (|| -> Result<()> {
        let request_started = Instant::now();
        let prefill_started = request_started;
        let (mut logits, cached_tokens) = loaded.prefill_suffix(
            prompt_tokens,
            params.max_tokens,
            || events.is_closed(),
            &mut progress,
            supervisor,
        )?;
        let prefill_duration = prefill_started.elapsed();
        progress.finish_prefill(prefill_duration);
        release_completed_prefill_scratch();
        let sampler = sampler_config(params);
        let mut runtime = grammar_runtime(params, registration)?;
        // Serial and slot-aware generation must activate the same grammar
        // and drain the same variant's splitter, including split DSML tags.
        let mut router = StreamRouter::new(registration, params.reasoning_forced_open, request_started);
        let max_tokens = decode_token_limit(
            params.max_tokens,
            prompt_tokens.len(),
            loaded.context_limit(),
        );
        let decode_started = Instant::now();
        progress.start_decode();
        let mut generated = Vec::with_capacity(max_tokens);
        let mut decoded_running = String::new();
        let mut sent_text = 0;
        let mut finish_reason = "length";

        let tokenizer = loaded.tokenizer.clone();
        let mut decoder = crate::serve::api::token_text::TokenTextDecoder::default();
        for step in 0..max_tokens {
            if events.is_closed() {
                anyhow::bail!("DeepSeek-V4 SSE client disconnected");
            }
            let (token, _) = sample(
                loaded,
                &logits,
                params,
                &sampler,
                &generated,
                &mut runtime,
                supervisor,
            )?;
            if loaded.eos_token_ids.contains(&token) {
                finish_reason = "stop";
                break;
            }
            if runtime.as_ref().is_some_and(|runtime| runtime.is_dead()) {
                finish_reason = "stop";
                break;
            }
            generated.push(token);
            let mut stopped = false;
            let fragment = decoder.push(&tokenizer, token);
            if !fragment.is_empty() {
                decoded_running.push_str(&fragment);
                let (visible, hit) = crate::serve::api::token_text::visible_until_stop(
                    &mut decoded_running,
                    &mut sent_text,
                    &params.stop_strings,
                );
                stopped = hit;
                router.push(&visible, &decoded_running, &mut runtime, registration, events)?;
                if let Some(ttft) = router.first_visible_at() {
                    progress.first_semantic_token(ttft);
                }
            }
            if stopped {
                finish_reason = "stop";
                break;
            }
            if step + 1 < max_tokens
                && accepted_single_tool_call_is_terminal(params, runtime.as_ref())
            {
                finish_reason = "stop";
                break;
            }
            if step + 1 < max_tokens {
                logits = loaded.commit_generated_token(token, supervisor)?;
            }
            progress.advance_decode(generated.len());
        }

        router.push(
            &decoded_running[sent_text..],
            &decoded_running,
            &mut runtime,
            registration,
            events,
        )?;
        if router.finish(&mut runtime, registration, events)? {
            finish_reason = "tool_calls";
        }
        validate_grammar_terminal(runtime.as_ref(), params.grammar_kind, finish_reason)?;
        if let Some(trace) = &params.omp_trace {
            trace.complete(prompt_tokens, &loaded.committed_tokens, cached_tokens)?;
        }
        let decode_duration = decode_started.elapsed();
        let semantic_ttft = router.first_visible_at().unwrap_or_else(|| request_started.elapsed());
        events
            .blocking_send(GenerationEvent::Done {
                finish_reason,
                prompt_tokens: prompt_tokens.len(),
                completion_tokens: generated.len(),
                stats: StreamStats {
                    prefill_time_secs: Some(prefill_duration.as_secs_f64()),
                    decode_time_secs: Some(decode_duration.as_secs_f64()),
                    total_time_secs: Some(
                        prefill_duration.as_secs_f64() + decode_duration.as_secs_f64(),
                    ),
                    time_to_first_token_ms: Some(semantic_ttft.as_secs_f64() * 1000.0),
                    prefill_tokens_per_sec: Some(
                        (prompt_tokens.len().saturating_sub(cached_tokens)) as f64
                            / prefill_duration.as_secs_f64().max(f64::EPSILON),
                    ),
                    decode_tokens_per_sec: Some(
                        generated.len() as f64 / decode_duration.as_secs_f64().max(f64::EPSILON),
                    ),
                    cached_prompt_tokens: Some(cached_tokens),
                    reasoning_tokens: None,
                    ..StreamStats::default()
                },
            })
            .map_err(|_| anyhow::anyhow!("DeepSeek-V4 SSE client disconnected"))?;
        loaded.commit_request_anchor();
        progress.complete(finish_reason, generated.len(), Some(semantic_ttft));
        Ok(())
    })();

    match run {
        Ok(()) => {
            scratch_guard.complete();
            Ok(SerialStreamEnd::TerminalSent)
        }
        Err(error)
            if events.is_closed()
                && supervisor.is_healthy()
                && !is_fatal_command_buffer_error(&error) =>
        {
            if let Some(counter) = cancellation_counter {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            let recovery = loaded.recover_after_cancellation();
            finish_cancellation_cache_recovery(supervisor, recovery, || loaded.reset_live_cache())?;
            progress.cancelled();
            tracing::info!("DeepSeek-V4 SSE stream dropped; generation cancelled");
            Ok(SerialStreamEnd::ClientClosed)
        }
        Err(error) => {
            progress.failed(&error);
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        finish_cancellation_cache_recovery, route_tool_content, send_visible,
        trigger_tool_grammar_on_raw_marker, CancellationCacheRecovery,
    };
    use crate::serve::api::engine_supervisor::EngineSupervisor;
    use crate::serve::api::grammar::{self, GrammarRuntime};
    use crate::serve::api::registry::{self, ToolCallSplitter};
    use crate::serve::api::sse::{DeltaKind, GenerationEvent};
    use std::time::{Duration, Instant};
    use tokio::sync::mpsc;

    #[test]
    fn cancellation_restore_failure_resets_cold_or_poisons_fail_closed() {
        let supervisor = EngineSupervisor::new();
        assert_eq!(
            finish_cancellation_cache_recovery(
                &supervisor,
                Err(anyhow::anyhow!("partial anchor restore")),
                || Ok(()),
            )
            .unwrap(),
            CancellationCacheRecovery::ResetCold
        );
        assert!(supervisor.is_healthy());

        let supervisor = EngineSupervisor::new();
        let error = finish_cancellation_cache_recovery(
            &supervisor,
            Err(anyhow::anyhow!("partial anchor restore")),
            || Err(anyhow::anyhow!("cache reset failed")),
        )
        .expect_err("double recovery failure must poison the worker");
        assert!(!supervisor.is_healthy());
        let detail = format!("{error:#}");
        assert!(detail.contains("partial anchor restore"));
        assert!(detail.contains("cache reset failed"));
    }

    #[test]
    fn semantic_ttft_is_recorded_once_on_the_first_visible_event() {
        let (events, mut receiver) = mpsc::channel(1);
        let request_started = Instant::now();
        let mut first_visible_at = None;

        send_visible(
            &events,
            GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text: "first".into(),
            },
            request_started,
            &mut first_visible_at,
        )
        .expect("send first visible event");
        assert!(matches!(
            receiver.blocking_recv(),
            Some(GenerationEvent::Delta { text, .. }) if text == "first"
        ));
        let first = first_visible_at.expect("first visible timestamp");

        send_visible(
            &events,
            GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text: "second".into(),
            },
            request_started
                .checked_sub(Duration::from_secs(1))
                .expect("earlier instant"),
            &mut first_visible_at,
        )
        .expect("send second visible event");
        assert_eq!(first_visible_at, Some(first));
    }

    #[test]
    fn deepseek_stream_splits_every_marker_and_emits_only_native_calls() {
        for (arch, outer, gap) in [
            ("deepseek4", "tool_calls", ""),
            ("deepseek41", " calls", " "),
        ] {
            let registration = registry::find_for_architecture(arch).unwrap();
            let reg = Some(&registration);
            let mut router = super::StreamRouter::new(reg, true, Instant::now());
            let (events, mut rx) = mpsc::channel(4096);
            let mut runtime = None;
            let path = format!("src/</｜DSML｜{gap}invoke>\n</｜DSML｜{outer}>/lib.rs");
            let raw = format!(
                "inspect</think>\n\n<｜DSML｜{outer}>\n\
                 <｜DSML｜{gap}invoke name=\"read_file\">\n\
                 <｜DSML｜{gap}parameter name=\"path\" string=\"true\">{path}</｜DSML｜{gap}parameter>\n\
                 </｜DSML｜{gap}invoke>\n\
                 <｜DSML｜{gap}invoke name=\"test\">\n\n</｜DSML｜{gap}invoke>\n\
                 </｜DSML｜{outer}>"
            );
            for (start, ch) in raw.char_indices() {
                let end = start + ch.len_utf8();
                router.push(&raw[start..end], &raw[..end], &mut runtime, reg, &events).unwrap();
            }
            assert!(router.finish(&mut runtime, reg, &events).unwrap());
            let mut reasoning = String::new();
            let mut calls = Vec::new();
            while let Ok(event) = rx.try_recv() {
                match event {
                    GenerationEvent::Delta { kind: DeltaKind::Reasoning, text } => reasoning.push_str(&text),
                    GenerationEvent::ToolCallDelta { index, name, arguments, .. } => {
                        if let Some(name) = name {
                            assert_eq!(index, calls.len());
                            calls.push((name, String::new()));
                        }
                        calls[index].1.push_str(&arguments.unwrap());
                    }
                    _ => panic!("{arch} leaked content or emitted a malformed tool delta"),
                }
            }
            assert_eq!(reasoning, "inspect");
            let calls: Vec<_> = calls
                .into_iter()
                .map(|(name, text)| (name, serde_json::from_str::<serde_json::Value>(&text).unwrap()))
                .collect();
            assert_eq!(calls, [
                ("read_file".to_owned(), serde_json::json!({"path":path})),
                ("test".to_owned(), serde_json::json!({})),
            ]);
        }
    }

    #[test]
    fn whitespace_before_deepseek_tool_call_is_not_visible_content() {
        let registration =
            registry::find_for("DeepSeek-V4-Flash-0731").expect("DeepSeek-V4 registration");
        let mut tools = ToolCallSplitter::from_registration(&registration);
        let mut body = super::ToolBody::new(Some(&registration));
        let mut pending_whitespace = Some(String::new());
        let mut index = 0;
        let mut saw = false;
        let mut runtime = None;
        let (events, mut receiver) = mpsc::channel(4);
        let mut first_visible_at = None;
        let raw = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">/tmp/Cargo.toml</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";

        route_tool_content(
            raw.into(),
            &mut tools,
            &mut body,
            &mut pending_whitespace,
            &mut index,
            &mut saw,
            &mut runtime,
            Some(&registration),
            &events,
            Instant::now(),
            &mut first_visible_at,
        )
        .expect("route DSML tool call");

        assert_eq!(pending_whitespace.as_deref(), Some(""));
        assert!(saw);
        assert!(matches!(
            receiver.try_recv(),
            Ok(GenerationEvent::ToolCallDelta { name: Some(name), .. }) if name == "read_file"
        ));
        assert!(
            receiver.try_recv().is_err(),
            "no content delta may precede the tool call"
        );
    }

    #[test]
    fn raw_tool_marker_triggers_lazy_grammar_before_splitter_tail_drains() {
        let registration =
            registry::find_for("DeepSeek-V4-Flash-0731").expect("DeepSeek-V4 registration");
        let grammar = grammar::parse("root ::= \"\\n\" \"<｜DSML｜invoke name=\\\"bash\\\">\"\n")
            .expect("parse synthetic DSML body grammar");
        let root = grammar.rule_id("root").expect("root rule");
        let mut grammar_runtime = GrammarRuntime::new(grammar, root).expect("grammar runtime");
        grammar_runtime.set_awaiting_trigger(true);
        let mut runtime = Some(grammar_runtime);

        trigger_tool_grammar_on_raw_marker(
            "preamble<｜DSML｜tool_calls>",
            &mut runtime,
            Some(&registration),
        )
        .expect("trigger raw tool marker");
        let runtime = runtime.as_mut().expect("runtime");
        assert!(!runtime.is_awaiting_trigger());
        assert!(runtime.accept_bytes(b"\n"));
        assert!(
            !runtime.accept_bytes("<｜DSML｜\n".as_bytes()),
            "the formerly unconstrained bare DSML prefix must be rejected"
        );
    }
}
