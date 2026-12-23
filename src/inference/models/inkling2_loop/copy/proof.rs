//! Independent cold lane + three serial consumers on one G2 worker. Save all
//! decision rows, including the row *after* the last delivery. Timings exclude
//! trace IO and checkpoint capture. This is an engagement test, not a B3 pair.
use super::*;
use crate::arch::entries::inkling2_loop::{REPO, REVISION, TAPS};
use crate::core::inkling_encoding::{asset_lock, InklingTokenizer};
use crate::inference::models::inkling2_loop::forward::{admission::Sample, Worker};
use mlx_native::MlxDevice;
use safetensors::{tensor::serialize, tensor::TensorView, Dtype};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::Write,
    path::PathBuf,
};

const METHODS: [Method; 3] = [Method::Off, Method::Prompt, Method::Context];
const C2: &str = "c27d3565c273897c0e0a8c38840da45ee95d2ab0c18a0b79865dbe5c33d4e5d2";

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

struct Evidence {
    root: PathBuf,
    log: File,
}

impl Evidence {
    fn record(&mut self, value: Value) -> Result<()> {
        writeln!(self.log, "{value}")?;
        Ok(())
    }

    fn save(
        &mut self,
        name: &str,
        target: &Target<'_>,
        row: &Row,
        event: Value,
    ) -> Result<[u8; 32]> {
        let mut views = Vec::with_capacity(5);
        for (key, values) in std::iter::once(("logits".to_owned(), &row.logits)).chain(
            TAPS.into_iter()
                .map(|t| format!("tap{t}"))
                .zip(&row.captures),
        ) {
            let view =
                TensorView::new(Dtype::F32, vec![values.len()], bytemuck::cast_slice(values))?;
            views.push((key, view));
        }
        let bytes = serialize(views, None)?;
        let file = format!("{name}.safetensors");
        File::create_new(self.root.join(&file))?.write_all(&bytes)?;
        let state = target.checkpoint(usize::MAX)?.digest();
        let best = row.greedy();
        let second = row
            .logits
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != best)
            .map(|(_, &x)| x)
            .fold(f32::NEG_INFINITY, f32::max);
        self.record(json!({
            "stage":"row", "file":file, "sha256":sha(&bytes), "event":event,
            "position":target.position(), "prefix_sha256":hex::encode(target.prefix_key()),
            "checkpoint_sha256":hex::encode(state), "valid":row.logits.len(),
            "logits_sha256":sha(bytemuck::cast_slice(&row.logits)),
            "next_top1":best, "margin":row.logits[best]-second,
        }))?;
        ensure!(row.logits.len() == TOKENS as usize && row.logits.iter().all(|v| v.is_finite()));
        ensure!(row
            .captures
            .iter()
            .all(|tap| tap.len() == 2304 && tap.iter().all(|x| x.is_finite())));
        Ok(state)
    }
}

fn parity(request: &Request<'_, '_>, cold: &Target<'_>, expected: &Row) -> Result<()> {
    ensure!(
        request.target().position() == cold.position(),
        "cursor mismatch"
    );
    ensure!(
        request.target().prefix_key() == cold.prefix_key(),
        "prefix mismatch"
    );
    let got = request.row();
    for (i, (a, b)) in std::iter::once((&got.logits, &expected.logits))
        .chain(got.captures.iter().zip(&expected.captures))
        .enumerate()
    {
        ensure!(
            bytemuck::cast_slice::<f32, u8>(a) == bytemuck::cast_slice::<f32, u8>(b),
            "bit mismatch in logits/tap tensor {i}"
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct Origin {
    match_start: usize,
    copy_start: usize,
    copy_end: usize,
}

// Independent longest-first suffix scan over canonical inputs.
// Ties: earliest for prompt, latest for context. Prompt's rolling query is
// search-only, never an eligible continuation (even for overlapping matches).
fn origin(method: Method, ids: &[u32], prompt: usize, room: usize) -> Option<Origin> {
    let (min, max, end): (usize, usize, usize) = match method {
        Method::Off => return None,
        Method::Prompt => (1, 3, prompt),
        Method::Context => (6, 12, ids.len()),
    };
    for n in (min..=max.min(ids.len())).rev() {
        let suffix = &ids[ids.len() - n..];
        let mut starts = (0..ids.len() - n).filter(|&i| ids[i..i + n] == *suffix);
        let hit = match method {
            Method::Prompt => starts.find(|&i| i + n <= prompt),
            _ => starts.next_back(),
        };
        if let Some(i) = hit {
            let start = i + n;
            return (start < end).then_some(Origin {
                match_start: i,
                copy_start: start,
                copy_end: end.min(start + 3.min(room)),
            });
        }
    }
    None
}

#[derive(Default, Serialize)]
struct Counts {
    proposed: usize,
    accepted: usize,
    full: usize,
    partial: usize,
    rejected_first: usize,
    discarded_tail: usize,
    bonus: usize,
    miss: usize,
    disabled: usize,
    from_generation: usize,
    lookup_ns: u128,
    decision_ns: u128,
    target_ns: u128,
}

impl Counts {
    fn add(&mut self, step: &Step, draft: &[u32], generated: bool) {
        if let Some(ns) = step.lookup_ns {
            self.proposed += draft.len();
            self.lookup_ns += ns;
            self.from_generation += usize::from(generated);
        }
        self.decision_ns += step.decision_ns;
        self.target_ns += step.target_ns;
        match step.decision {
            Decision::Accepted => {
                self.accepted += 1;
                self.full += usize::from(step.offset + 1 == draft.len());
            }
            Decision::Correction => {
                self.partial += usize::from(step.offset > 0);
                self.rejected_first += usize::from(step.offset == 0);
                self.discarded_tail += draft.len() - step.offset - 1;
            }
            Decision::Bonus => self.bonus += 1,
            Decision::Miss => self.miss += 1,
            Decision::Off => self.disabled += 1,
        }
    }
}

struct Case {
    name: &'static str,
    prompt: Vec<u32>,
    budget: usize,
}

impl Case {
    fn run(
        &self,
        lanes: &mut [Target<'_>],
        out: &mut Evidence,
        counts: &mut [Counts; 3],
    ) -> Result<(Vec<u32>, [u8; 32])> {
        let name = self.name;
        let prompt = &self.prompt;
        out.record(json!({"stage":"request", "case":name, "ids":prompt, "budget":self.budget}))?;
        for t in lanes.iter_mut() {
            t.reset()?;
        }
        let (cold, consumers) = lanes.split_first_mut().context("missing cold target")?;
        let start = Instant::now();
        let mut expected = cold.prefill(prompt)?;
        let mut state = out.save(
            &format!("{name}-cold-0"),
            cold,
            &expected,
            json!({"prefill_ns":start.elapsed().as_nanos()}),
        )?;
        let mut requests = Vec::with_capacity(3);
        for (target, method) in consumers.iter_mut().zip(METHODS) {
            let start = Instant::now();
            let req = Request::start(target, prompt, self.budget, method, Policy::Greedy)?;
            let actual = out.save(
                &format!("{name}-{method:?}-0"),
                req.target(),
                req.row(),
                json!({"method":method, "prefill_and_index_ns":start.elapsed().as_nanos()}),
            )?;
            ensure!(
                actual == state,
                "{name} {method:?}: prefill checkpoint mismatch"
            );
            parity(&req, cold, &expected)?;
            requests.push(req);
        }
        ensure!(requests.len() == METHODS.len());
        let mut ids = prompt.clone();
        let mut offsets = [0; 3];
        let mut outputs: [Vec<u32>; 3] = std::array::from_fn(|_| Vec::new());
        for n in 1..=self.budget {
            // Independent spec-off selection, lower index wins exact ties.
            let start = Instant::now();
            let id = expected
                .logits
                .iter()
                .enumerate()
                .rev()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32;
            let selection = start.elapsed().as_nanos();
            let start = Instant::now();
            expected = cold.token(id)?;
            state = out.save(
                &format!("{name}-cold-{n}"),
                cold,
                &expected,
                json!({"id":id, "decision_ns":selection, "target_ns":start.elapsed().as_nanos()}),
            )?;
            for (i, req) in requests.iter_mut().enumerate() {
                let method = METHODS[i];
                let offset = offsets[i];
                let source = if offset == 0 {
                    origin(method, &ids, prompt.len(), self.budget + 1 - n)
                } else {
                    None
                };
                let start = Instant::now();
                let step = req.step()?.context("early end of copy request")?;
                let elapsed = start.elapsed().as_nanos();
                let draft = req.draft();
                let actual = out.save(
                    &format!("{name}-{method:?}-{n}"),
                    req.target(),
                    req.row(),
                    json!({"method":method, "draft":draft, "source":source, "step":step,
                        "elapsed_ns":elapsed, "rollback_rows":0}),
                )?;
                ensure!(
                    actual == state,
                    "{name} {method:?} row {n}: checkpoint mismatch"
                );
                parity(req, cold, &expected)?;
                ensure!(
                    step.id == id && step.offset == offset,
                    "wrong canonical ID or offset"
                );
                ensure!(step.lookup_ns.is_some() == (offset == 0 && method != Method::Off));
                if offset == 0 {
                    let wanted = source
                        .as_ref()
                        .map_or(&[][..], |s| &ids[s.copy_start..s.copy_end]);
                    ensure!(
                        draft == wanted,
                        "{name} {method:?} row {n}: {draft:?} != {wanted:?}"
                    );
                }
                let decision = if method == Method::Off {
                    Decision::Off
                } else if draft.is_empty() {
                    Decision::Miss
                } else if offset == draft.len() {
                    Decision::Bonus
                } else if draft[offset] == id {
                    Decision::Accepted
                } else {
                    Decision::Correction
                };
                ensure!(decision == step.decision);
                offsets[i] = if decision == Decision::Accepted {
                    offset + 1
                } else {
                    0
                };
                let generated = source.is_some_and(|s| s.copy_start >= prompt.len());
                counts[i].add(&step, draft, generated);
                outputs[i].push(step.id);
                if name == "boundary" && method != Method::Off {
                    ensure!(draft.len() == 1, "last context position not exercised");
                }
            }
            ids.push(id);
            if id == EOS {
                break;
            }
        }
        for req in &mut requests {
            ensure!(req.step()?.is_none() && req.target().position() == ids.len());
        }
        let delivered = ids.split_off(prompt.len());
        if name == "boundary" {
            ensure!(cold.token(1).is_err() && cold.checkpoint(usize::MAX)?.digest() == state);
        }
        out.record(json!({"stage":"complete", "case":name, "cold":delivered,
            "methods":METHODS, "outputs":outputs, "final_position":cold.position(),
            "checkpoint_sha256":hex::encode(state), "exact":true}))?;
        Ok((delivered, state))
    }
}

fn run(out: &mut Evidence) -> Result<()> {
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let tokenizer = InklingTokenizer::load(&PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?))?;
    let repeated = tokenizer.ordinary(&" red green blue".repeat(5))?;
    let base = "1 + 0 + 0 = 1\n2 + 0 + 0 = 2\n";
    let boundary = tokenizer.ordinary(&" red green blue".repeat(12))?;
    let capacity = boundary.len() + 1;
    let cases = [
        Case {
            name: "repeated",
            prompt: repeated.clone(),
            budget: 9,
        },
        Case {
            name: "partial",
            prompt: tokenizer.ordinary(&format!("{base}3 + 0 + 0 ="))?,
            budget: 4,
        },
        Case {
            name: "divergent",
            prompt: tokenizer.ordinary(&format!("{base}4 + 0 + 0 = "))?,
            budget: 4,
        },
        Case {
            name: "miss",
            prompt: tokenizer.ordinary("fn main()")?,
            budget: 2,
        },
        Case {
            name: "again",
            prompt: repeated,
            budget: 9,
        },
        Case {
            name: "boundary",
            prompt: boundary,
            budget: 1,
        },
    ];
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let ledger = crate::serve::resident_memory::process();
    ensure!(ledger.total() == 0, "requires an isolated worker");
    let binary = crate::core::sha256::compute_file_sha256(&env::current_exe()?)?;
    out.record(json!({
        "stage":"control", "schema":"hf2q.adr070.d2b.copy.v1", "qualified":false,
        "source_numeric":false, "speed_verdict":"not measured as a paired benchmark",
        "arithmetic":Target::ARITHMETIC, "source":REPO, "revision":REVISION,
        "tokenizer_sha256":asset_lock("tiktoken/tokenizer.model")["sha256"],
        "binary_sha256":binary, "args":env::args().collect::<Vec<_>>(),
        "device":device.metal_device().name(), "precompiled":env::var("MLX_PRECOMPILED_METALLIB")?,
        "capacity":capacity, "methods":METHODS, "serial":true, "policy":"greedy",
        "prompt_match":[1,3], "context_match":[6,12], "k":3, "stop_id":EOS,
        "gates_sha256":sha(include_bytes!("../../../../../scripts/fixtures/adr070-gates.json")),
        "d2a_sha256":sha(include_bytes!("../../../../../scripts/fixtures/adr070-draft-authority.json")),
    }))?;
    for case in &cases {
        let bytes = tokenizer.decode_bytes(&case.prompt)?;
        out.record(json!({
            "stage":"fixture", "case":case.name, "prompt":std::str::from_utf8(&bytes)?,
            "ids":case.prompt, "budget":case.budget, "sha256":sha(&bytes),
        }))?;
        ensure!(case.prompt.len() + case.budget <= capacity);
    }
    let start = Instant::now();
    let mut lanes = Target::load_lanes(&worker, &path, capacity, 4)?;
    let load = start.elapsed().as_nanos();
    out.record(
        json!({"stage":"placed", "identity":lanes[0].identity(), "load_ns":load,
        "admission":lanes[0].admission(), "ledger":ledger.total()}),
    )?;
    ensure!(
        lanes[0].identity() == C2,
        "expected official C2 text identity"
    );
    for policy in [Policy::Sampled, Policy::Tree] {
        ensure!(Request::start(&mut lanes[1], &[1], 1, Method::Prompt, policy).is_err());
    }
    for (prompt, budget) in [(&[TOKENS][..], 1), (&[1], capacity)] {
        ensure!(Request::start(
            &mut lanes[1],
            prompt,
            budget,
            Method::Context,
            Policy::Greedy
        )
        .is_err());
        ensure!(lanes[1].position() == 0);
    }
    let mut counts = std::array::from_fn(|_| Counts::default());
    let mut first = None;
    for case in &cases {
        let result = case
            .run(&mut lanes, out, &mut counts)
            .with_context(|| case.name)?;
        let sample = lanes[0]
            .admission()
            .unwrap()
            .observe(Sample::read(&device)?)?;
        out.record(
            json!({"stage":"observed", "case":case.name, "sample":sample,
            "decoded_hex":hex::encode(tokenizer.decode_bytes(&result.0)?)}),
        )?;
        match case.name {
            "repeated" => first = Some(result),
            "again" => ensure!(first.as_ref() == Some(&result), "reassigned lane drift"),
            _ => {}
        }
    }
    drop(lanes);
    out.record(json!({"stage":"released", "sample":Sample::read(&device)?,
        "ledger":ledger.total(), "methods":METHODS, "counts":counts}))?;
    ensure!(ledger.total() == 0);
    ensure!(counts[0].disabled > 0 && counts[0].proposed == 0 && counts[0].lookup_ns == 0);
    for c in &counts[1..] {
        ensure!(
            c.full > 0 && c.partial > 0 && c.rejected_first > 0 && c.discarded_tail > 0,
            "missing real acceptance, partial or rejection evidence"
        );
        ensure!(c.bonus > 0 && c.miss > 0 && c.disabled == 0);
    }
    ensure!(counts[1].from_generation == 0 && counts[2].from_generation > 0);
    Ok(())
}

#[test]
#[ignore = "reserved Metal device, H tokenizer, verified C2 and fresh HF2Q_INKLING_COPY/target destination"]
fn converted_copy_parity() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let root = PathBuf::from(env::var("HF2Q_INKLING_COPY")?).join("target");
    fs::create_dir(&root)?;
    let log = File::create_new(root.join("copy.jsonl"))?;
    let mut out = Evidence { root, log };
    let result = run(&mut out);
    out.record(json!({"stage":"result", "passed":result.is_ok(),
        "error":result.as_ref().err().map(|e| format!("{e:#}")), "qualified":false}))?;
    result
}
