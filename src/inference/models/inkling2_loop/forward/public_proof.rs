//! Opt-in real-model evidence. Observe settled production buffers, never Trace's host graph.
use super::*;
use crate::core::inkling_encoding::{Channel, Chat, Event, InklingTokenizer, EOS};
use safetensors::{tensor::TensorView, Dtype};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

const QUESTION: &str = "What is 2+2? Reply with only the answer.";
const BUDGET: usize = 64;

#[derive(Default)]
pub(super) struct Capture {
    tensors: BTreeMap<String, Vec<u8>>,
    positions: Vec<Value>,
}

impl Capture {
    fn add(&mut self, key: String, values: &[f32]) -> Result<()> {
        ensure!(
            self.tensors
                .insert(key.clone(), bytemuck::cast_slice(values).to_vec())
                .is_none(),
            "duplicate production capture {key}"
        );
        Ok(())
    }

    fn begin(&mut self, token: u32, phase: &str) {
        self.positions
            .push(json!({"position":self.positions.len(), "token_id":token,
            "phase":phase, "visits":[]}));
    }

    pub(super) fn input(
        &mut self,
        position: usize,
        logical: usize,
        visit: Visit,
        live: &[f32],
        blocks: &[Vec<f32>],
        bank: Option<&[Vec<f32>]>,
    ) -> Result<()> {
        let visits = self.positions[position]["visits"]
            .as_array_mut()
            .context("missing production capture position")?;
        ensure!(visits.len() == logical, "out-of-order production visit");
        visits.push(
            json!({"logical":logical, "physical":visit.physical, "pass":visit.pass,
            "cache_slot":visit.cache_slot, "global":visit.global,
            "blocks":blocks.len(), "bank":bank.map_or(0, <[_]>::len)}),
        );
        let prefix = format!("position{position}/visit{logical:02}");
        self.add(format!("{prefix}/live"), live)?;
        self.add(format!("{prefix}/blocks"), &vecs(blocks))?;
        self.add(format!("{prefix}/bank"), &vecs(bank.unwrap_or_default()))
    }

    pub(super) fn output(&mut self, position: usize, logical: usize, live: &[f32]) -> Result<()> {
        self.add(format!("position{position}/visit{logical:02}/output"), live)
    }

    pub(super) fn row(&mut self, position: usize, row: &Row) -> Result<()> {
        ensure!(
            self.positions[position]["visits"].as_array().map(Vec::len) == Some(48),
            "incomplete production visit capture"
        );
        self.add(format!("position{position}/captures"), &vecs(&row.captures))?;
        self.add(format!("position{position}/logits"), &row.logits)
    }

    pub(super) fn device(&mut self, position: usize, visit: DeviceVisit) -> Result<()> {
        let blocks = visit
            .blocks
            .iter()
            .map(floats)
            .collect::<Result<Vec<_>>>()?;
        let bank = visit
            .bank
            .as_ref()
            .map(|rows| rows.iter().map(floats).collect::<Result<Vec<_>>>())
            .transpose()?;
        self.input(
            position,
            visit.logical,
            visit.visit,
            &floats(&visit.live)?,
            &blocks,
            bank.as_deref(),
        )?;
        self.output(
            position,
            visit.logical,
            &floats(&visit.output.context("missing settled visit output")?)?,
        )
    }

    fn write(&self, file: &mut File) -> Result<()> {
        let views = self
            .tensors
            .iter()
            .map(|(key, bytes)| {
                Ok((
                    key.as_str(),
                    TensorView::new(Dtype::F32, vec![bytes.len() / 4], bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        file.write_all(&safetensors::tensor::serialize(views, None)?)?;
        file.sync_all()?;
        Ok(())
    }
}

// Handles only: no extra GPU allocations, copies, dispatches or fences. A chain
// pool owns a distinct output for each visit until its existing completion fence.
pub(super) struct DeviceVisit {
    logical: usize,
    visit: Visit,
    live: MlxBuffer,
    blocks: Vec<MlxBuffer>,
    bank: Option<Vec<MlxBuffer>>,
    pub(super) output: Option<MlxBuffer>,
}

impl DeviceVisit {
    pub(super) fn input(
        logical: usize,
        visit: Visit,
        live: &MlxBuffer,
        blocks: &[MlxBuffer],
        bank: Option<&[MlxBuffer]>,
    ) -> Self {
        Self {
            logical,
            visit,
            live: live.clone(),
            blocks: blocks.to_vec(),
            bank: bank.map(<[_]>::to_vec),
            output: None,
        }
    }
}

fn path(name: &str) -> Result<PathBuf> {
    let path: PathBuf = std::env::var_os(name)
        .with_context(|| format!("missing {name}"))?
        .into();
    ensure!(
        path.is_absolute(),
        "{name} must be an explicit absolute path"
    );
    Ok(path)
}

fn private_file(path: &Path) -> Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("create private evidence {}", path.display()))
}

#[test]
#[ignore = "exclusive Metal; complete public GGUF and explicit private evidence paths required"]
fn real_public_question() -> Result<()> {
    let model = path("HF2Q_INKLING_PUBLIC_MODEL")?;
    let capture_path = path("HF2Q_INKLING_PUBLIC_CAPTURE")?;
    let report_path = path("HF2Q_INKLING_PUBLIC_REPORT")?;
    // Reserve both outputs before loading the model. Never replace existing evidence.
    let mut capture_file = private_file(&capture_path)?;
    let mut report_file = private_file(&report_path)?;
    let file = mlx_native::GgufFile::open(&model)?;
    let tokenizer = InklingTokenizer::from_gguf(&file)?;
    let chat: Chat = serde_json::from_value(json!({
        "messages":[{"role":"user","content":QUESTION}], "reasoning_effort":"none"
    }))?;
    let prompt = tokenizer.render(&chat, &[])?;
    let capacity = prompt.ids.len() + BUDGET;
    let weight_identity = Target::public_weight_identity(&file)?;
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut warning_log = tempfile::tempfile()?;
    let _warnings = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(std::sync::Mutex::new(warning_log.try_clone()?))
            .finish(),
    );
    let (mut targets, tower) = Target::load_public_serving(
        &worker,
        &model,
        &file,
        capacity,
        1,
        1,
        None,
        None,
        None,
        None,
        &weight_identity,
        tokenizer.semantic_identity(),
    )?;
    ensure!(tower.is_none(), "unexpected text-only projector");
    let mut target = targets.pop().context("missing production target")?;
    // Replay the observed 256 KiB system-counter anomaly on the real loaded
    // model, without inducing host pressure or changing its memory allocation.
    let mut swap_sample = admission::Sample::read(&device)?;
    let actual_swap_used = swap_sample.swap_used;
    swap_sample.swap_used = actual_swap_used
        .checked_add(262_144)
        .context("swap counter overflow")?;
    let reservation = target
        .admission()
        .context("missing real-model reservation")?;
    let swap_observation = serde_json::to_value(reservation.observe(swap_sample)?)?;
    reservation.observe(swap_sample)?;
    target.public_capture = Some(Capture::default());
    let mut next = None;
    for &token in &prompt.ids {
        target
            .public_capture
            .as_mut()
            .unwrap()
            .begin(token, "prompt");
        next = Some(target.token(token)?.greedy() as u32);
    }
    let mut next = next.context("empty native question prompt")?;
    let mut generated = Vec::new();
    let mut answer = String::new();
    let mut thinking = String::new();
    let mut parser = crate::core::inkling_encoding::Parser::new(&tokenizer, 0);
    let mut stopped = false;
    for _ in 0..BUDGET {
        generated.push(next);
        parser.feed(&[next], |event| {
            if let Event::Delta(channel, text) = event {
                match channel {
                    Channel::Text => answer.push_str(text),
                    Channel::Thinking => thinking.push_str(text),
                }
            }
        })?;
        if next == EOS {
            stopped = true;
            break;
        }
        target
            .public_capture
            .as_mut()
            .unwrap()
            .begin(next, "generated");
        next = target.token(next)?.greedy() as u32;
    }
    let capture = target
        .public_capture
        .take()
        .context("missing production capture")?;
    capture.write(&mut capture_file)?;
    let input_ids: Vec<_> = capture
        .positions
        .iter()
        .map(|row| row["token_id"].clone())
        .collect();
    std::io::Seek::rewind(&mut warning_log)?;
    let mut warning_text = String::new();
    std::io::Read::read_to_string(&mut warning_log, &mut warning_text)?;
    ensure!(
        warning_text
            .lines()
            .filter(|line| line.contains("Inkling system swap grew"))
            .count()
            == 1,
        "expected one swap warning across repeated observations: {warning_text:?}"
    );
    let report = json!({
        "schema":"inkling-public-production-capture-v1", "qualified":false,
        "route":"Target::load_public_serving; Target::token; disabled Trace; default serial native graph",
        "rounding":"production BF16 attention/depth learned RMS/writers; public F32 expert arithmetic without activation quantization",
        "capture_semantics":"post-restart incoming live/blocks/consumed bank; settled post-FFN output; flattened F32 tensors; empty blocks/bank have length zero",
        "swap_warning_regression":{"fault_injected_counter_bytes":262144,
            "actual_swap_used_before_replay":actual_swap_used, "replayed_observation":swap_observation,
            "warning_log":warning_text, "note":"counter replay only, not a real host-pressure or B3 qualification claim"},
        "history":"empty model state at position0; replay each logical visit over input_token_ids in order; EOS is generated but not forwarded",
        "prompt_text":QUESTION, "native_prompt":String::from_utf8(tokenizer.decode_bytes(&prompt.ids)?)?,
        "prompt_token_ids":prompt.ids, "input_token_ids":input_ids,
        "generated_token_ids":generated, "generated_text":answer, "thinking_text":thinking,
        "generated_native_text":String::from_utf8(tokenizer.decode_bytes(&generated)?)?,
        "stopped_on_eos":stopped, "generation_budget":BUDGET, "capacity":capacity,
        "positions":capture.positions, "capture_file":capture_path, "model_path":model,
        "weight_identity":weight_identity, "tokenizer_identity":tokenizer.semantic_identity(),
        "binary_sha256":crate::core::sha256::compute_file_sha256(&std::env::current_exe()?)?,
        "device":device.metal_device().name(),
        "precompiled_metallib":std::env::var("MLX_PRECOMPILED_METALLIB").ok(),
    });
    serde_json::to_writer_pretty(&mut report_file, &report)?;
    report_file.write_all(b"\n")?;
    report_file.sync_all()?;
    ensure!(
        stopped,
        "real public question exhausted generation budget; see {}",
        report_path.display()
    );
    parser.finish()?;
    ensure!(
        answer.trim() == "4",
        "real public question answered {answer:?}; see {}",
        report_path.display()
    );
    println!(
        "public answer {answer:?}; capture {}; report {}",
        capture_path.display(),
        report_path.display()
    );
    Ok(())
}
