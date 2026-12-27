//! `hf2q generate` for DeepSeek V4.1: one request on the engine `serve` loads.

use std::io::Write;

use anyhow::{bail, ensure, Context, Result};

use mlx_native::gguf::GgufFile;

use super::api::engine::{Engine, EngineMode, SamplingParams};
use super::api::schema::{ChatMessage, MessageContent};
use super::api::sse::{DeltaKind, GenerationEvent};
use super::api::token_text::without_written;
use crate::cli;
use crate::core::deepseek_v41_encoding::V41PromptTokenizer;

pub(super) fn cmd_generate(args: cli::GenerateArgs, gguf: &GgufFile) -> Result<()> {
    ensure!(
        args.mmproj.is_none() && args.image.is_none(),
        "`hf2q generate` is text only for DeepSeek V4.1; use `hf2q serve` for images"
    );
    ensure!(
        args.chat_template.is_none() && args.chat_template_file.is_none(),
        "DeepSeek V4.1 has its own prompt format, so --chat-template does not apply to it"
    );
    ensure!(!args.benchmark, "--benchmark does not support DeepSeek V4.1");
    ensure!(args.max_tokens > 0, "--max-tokens must be at least 1");

    let message = ChatMessage {
        role: "user".to_owned(),
        content: Some(MessageContent::Text(super::resolve_prompt(&args)?)),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    };
    let thinking = !args.no_thinking;
    let prompt = super::deepseek_encoding::encode_v41(&[message], None, thinking, None)?;
    let (tokenizer, _) = crate::inference::models::deepseek4::admission::tokenizer(gguf)?;
    let tokens = V41PromptTokenizer::for_embedded(tokenizer)?.encode(&prompt)?;
    // Room for this one conversation leaves the most memory for the drafter.
    let context = u32::try_from(tokens.len() + args.max_tokens)
        .context("the prompt and --max-tokens are too long")?
        .max(gguf.metadata_u32("deepseek41.attention.sliding_window").unwrap_or(0));

    let engine = super::load_engine(
        &args.model,
        &super::multi_model::EngineConfig {
            tokenizer_path: args.tokenizer.clone(),
            config_path: args.config.clone(),
            requested_context: super::operator_settings::requested_context(Some(context), None)
                .map_err(anyhow::Error::msg)?,
            queue_capacity: 1,
            engine_mode: EngineMode::SlotAware { max_slots: 1 },
            ..Default::default()
        },
    )?;
    let params = SamplingParams {
        temperature: args.temperature as f32,
        top_p: args.top_p as f32,
        top_k: args.top_k,
        min_p: args.min_p as f32,
        repetition_penalty: args.repetition_penalty as f32,
        max_tokens: args.max_tokens,
        logit_bias: if args.ignore_eos {
            engine.eos_token_ids().iter().map(|&id| (id, -1e9)).collect()
        } else {
            Default::default()
        },
        reasoning_forced_open: thinking,
        v41_options: Some(super::deepseek_encoding::v41_options(thinking, None)?),
        ..Default::default()
    };

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("start the async runtime")?;
    runtime.block_on(async {
        let answer = stream(&engine, tokens, params).await;
        // The worker owns the model: let it release the memory either way.
        let stopped = engine.shutdown().await;
        answer.and(stopped)
    })
}

/// Print the reply as it arrives, thinking included, then its speed.
async fn stream(engine: &Engine, tokens: Vec<u32>, params: SamplingParams) -> Result<()> {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    let mut events = engine.supervise_stream_events(receiver);
    engine.generate_stream(tokens, params, sender, None, Vec::new()).await?;
    let mut stdout = std::io::stdout();
    let mut thinking = false;
    while let Some(event) = events.recv().await {
        match event {
            GenerationEvent::Delta { kind, text } => {
                let reasoning = matches!(kind, DeltaKind::Reasoning);
                if thinking && !reasoning {
                    write!(stdout, "</think>")?;
                }
                thinking = reasoning;
                write!(stdout, "{}", without_written(text))?;
                stdout.flush()?;
            }
            GenerationEvent::Done { prompt_tokens, completion_tokens, stats, .. } => {
                writeln!(stdout)?;
                eprintln!(
                    "{prompt_tokens} prompt tokens ({:.1} tok/s), {completion_tokens} generated tokens ({:.1} tok/s)",
                    stats.prefill_tokens_per_sec.unwrap_or(0.0),
                    stats.decode_tokens_per_sec.unwrap_or(0.0),
                );
                return Ok(());
            }
            GenerationEvent::Error(error) => bail!("{error}"),
            GenerationEvent::ToolCallDelta { .. } | GenerationEvent::Logprobs(_) => {}
        }
    }
    bail!("the engine stopped before the reply was complete")
}
