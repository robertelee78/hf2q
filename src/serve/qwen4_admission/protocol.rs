//! Isolated single-user integration probe. No public launcher or cache service.
use super::*;
use crate::core::qwen4_encoding::{Qwen4Tokenizer, VOCAB};
use crate::inference::models::qwen4exp::forward;
use crate::serve::api::{grammar::json_schema::schema_to_gbnf, qwen4, AppState, ServerConfig};
use clap::Parser;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command, sync::atomic::AtomicBool};

struct Target<'a> {
    graph: forward::Graph<'a>,
    table: ple::Reader<'a>,
    plan: cache::Plan,
    device: &'a MlxDevice,
    context: usize,
    budget: &'a plan::Slot,
    slot: Option<cache::Cache>,
    prefix: Option<(Vec<u32>, cache::Anchor)>,
    logits: Vec<f32>,
}

impl Target<'_> {
    fn feed(&mut self, ids: &[u32], cancel: &dyn Fn() -> bool) -> Result<()> {
        ensure!(!cancel(), "client disconnected");
        let slot = self.slot.as_mut().context("prefill required")?;
        let first = slot.progress().target.next_absolute;
        let tokens: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let absolute = first + i as u32;
                cache::Token {
                    id,
                    absolute,
                    rope: [absolute; 3],
                    segment: 0,
                    valid: true,
                }
            })
            .collect();
        let output = self.graph.step(
            slot,
            &mut self.table,
            forward::Window {
                tokens: &tokens,
                media: Default::default(),
                pending_limit: (self.budget.pending_except_ple + self.budget.pending_ple) as usize,
                cancel: &AtomicBool::new(false),
            },
        )?;
        ensure!(
            output.logits.len() == ids.len() * VOCAB as usize,
            "wrong vocabulary size"
        );
        self.logits = output.logits;
        Ok(())
    }

    fn last(&mut self) -> &mut [f32] {
        self.logits.last_chunk_mut::<{ VOCAB as usize }>().unwrap()
    }
}

impl qwen4::Graph for Target<'_> {
    fn prefill(&mut self, ids: &[u32], cancel: &dyn Fn() -> bool) -> Result<(usize, &mut [f32])> {
        ensure!(
            self.slot.is_none() && !ids.is_empty(),
            "out of sequence prefill"
        );
        let mut slot = cache::Cache::allocate(
            self.plan.clone(),
            self.context,
            cache::Backend::Metal(self.device),
            self.budget.committed as usize,
        )?;
        let mut cached = 0;
        if let Some((prefix, image)) = self.prefix.take() {
            if ids.starts_with(&prefix) && prefix.len() < ids.len() {
                slot.restore(image.key, &image.bytes)?;
                cached = prefix.len();
            }
        }
        self.slot = Some(slot);
        // Save the settled prompt preceding the generation suffix. Replaying
        // the last window also regenerates logits, never sampled scratch.
        let width = self.table.charge().envelope.tokens.min(32);
        let mut chunks = ids[cached..].chunks(width).peekable();
        while let Some(chunk) = chunks.next() {
            if chunks.peek().is_none() {
                let n = ids.len() - chunk.len();
                if n > 0 {
                    let image = self
                        .slot
                        .as_ref()
                        .unwrap()
                        .snapshot(self.budget.anchor as usize)?;
                    self.prefix = Some((ids[..n].to_vec(), image));
                }
            }
            self.feed(chunk, cancel)?;
        }
        eprintln!("prefill tokens={} restored={cached}", ids.len());
        Ok((cached, self.last()))
    }

    fn decode(&mut self, id: u32, cancel: &dyn Fn() -> bool) -> Result<&mut [f32]> {
        self.feed(&[id], cancel)?;
        Ok(self.last())
    }

    fn finish(&mut self, commit: bool) -> Result<()> {
        if !commit {
            self.prefix = None;
        }
        self.slot = None;
        self.logits = Vec::new();
        eprintln!("settled commit={commit}");
        Ok(())
    }
}

#[test]
#[ignore = "isolated M5 Max with official paired Qwen4 BF16, tokenizer and fresh output directory"]
fn native_protocol() -> Result<()> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "requires explicit opt-in"
    );
    let path = std::env::var("HF2Q_QWEN4_L2_OFFICIAL")?;
    let source_dir = PathBuf::from(std::env::var("HF2Q_QWEN4_SOURCE")?);
    let out = PathBuf::from(std::env::var("HF2Q_QWEN4_TRANSCRIPTS")?);
    std::fs::create_dir(&out)?;
    let cli::Command::Info(info) = cli::Cli::try_parse_from([
        "hf2q",
        "info",
        "--model",
        &path,
        "--experimental-qwen4-ple",
        "ssd-prefetch",
        "--ctx",
        "8192",
        "--scheduler",
        "inflight-batched",
        "--max-slots",
        "1",
        "--slot-spill-budget",
        "0",
        "--lcp-resume-budget",
        "16MiB",
    ])?
    .command
    else {
        unreachable!()
    };
    let config = resolve(&info.planning, None, info.lcp_resume_budget.as_deref())?;
    let (report, _reservation, set, device) = reserve(Path::new(&path), &config, None)?;
    std::fs::write(
        out.join("admission.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    let decision = report.decision.context("missing decision")?;
    ensure!(
        decision.slots == 1 && decision.profile == "qwen4exp-bf16",
        "wrong profile"
    );
    let context = decision.context_per_slot;
    let bytes = decision.bytes;
    let source = forward::Source::from_verified(set)?;
    let d = source.descriptor();
    let hash = |s: &str| -> [u8; 32] { Sha256::digest(s).into() };
    let plan = cache::Plan::new(&cache::Identity {
        conversation: hash(&uuid::Uuid::new_v4().to_string()),
        generation: 1,
        model_set: d.model_set,
        profile: hash(&d.profile),
        tokenizer: d.token_map,
        encoding: hash("qwen4exp.original-bpe"),
        media: None,
        numerics: hash("qwen4exp.bf16.f32-recurrent"),
        precision: cache::Precision::Bf16,
        sampling: hash("prompt-only.no-sampler-state"),
        native_mtp: None,
        external_draft: None,
        steering: vec![],
        graft: None,
        extensions: vec![],
        packed: false,
    })?;
    let graph = source.load(
        &device,
        (bytes.weights.body + bytes.weights.shared_embedding_and_head) as usize,
    )?;
    let table = source.table.load(
        ple::Placement::SsdPrefetch,
        bytes.ple.envelope,
        Some(&device),
        &AtomicBool::new(false),
    )?;
    let mut target = Target {
        graph,
        table,
        plan,
        device: &device,
        context,
        budget: &bytes.per_slot,
        slot: None,
        prefix: None,
        logits: vec![],
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/adr069_protocol.py");
    let schema = Command::new("python3")
        .arg(&script)
        .args(["--mode", "print-schema"])
        .output()?;
    ensure!(schema.status.success(), "could not obtain protocol schema");
    let grammar = schema_to_gbnf(&serde_json::from_slice(&schema.stdout)?)?;
    let mut failures = Vec::new();
    for mode in ["locked", "schema", "gcd", "ordinary", "r2c"] {
        target.prefix = None;
        let state = AppState::new(ServerConfig {
            gcd: mode == "gcd",
            gcd_schema_grammar: matches!(mode, "locked" | "schema").then(|| grammar.clone()),
            gcd_schema_locked: mode == "locked",
            engine_mode: EngineMode::SerialFifo,
            ..Default::default()
        });
        let (router, mut jobs) = qwen4::register(
            state,
            crate::arch::entries::qwen4exp::ENTRY.arch,
            "Qwen/Qwen4-35B-A3B".into(),
            context,
            Qwen4Tokenizer::load(&source_dir)?,
        )?;
        let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))?;
        let port = listener.local_addr()?.port().to_string();
        let server = runtime.spawn(async move { axum::serve(listener, router).await });
        let file = std::fs::File::create_new(out.join(format!("{mode}.jsonl")))?;
        let path = script.clone();
        let r2c = out.join("r2c-artifacts");
        let client = runtime.spawn_blocking(move || {
            let status = if mode == "r2c" {
                Command::new("bash")
                    .arg(path.with_file_name("test_r2c_structured_outputs.sh"))
                    .env("BASE_URL", format!("http://127.0.0.1:{port}"))
                    .env("MODEL", "Qwen/Qwen4-35B-A3B")
                    .env("ARTIFACT_DIR", r2c)
                    .stdout(file)
                    .status()
            } else {
                Command::new("python3")
                    .arg(path)
                    .args(["--port", &port, "--mode", mode, "--timeout", "600",
                        "--nonce", "7cc8602f63d6470c8307a79dae800316", "--line-contract"])
                    .stdout(file)
                    .status()
            };
            server.abort();
            status
        });
        while let Some(job) = jobs.blocking_recv() {
            job.run(&mut target)?;
        }
        if !runtime.block_on(client)??.success() {
            failures.push(mode);
        }
    }
    ensure!(failures.is_empty(), "failed protocols: {failures:?}");
    Ok(())
}
