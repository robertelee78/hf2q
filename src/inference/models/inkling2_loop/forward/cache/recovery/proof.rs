//! Isolated converted-Metal witness. The saved IDs, lossless F32 head tapes,
//! frame and all visit/plane digests are usable without parsing console output.
use super::*;
use crate::{
    core::inkling_encoding::{InklingTokenizer, EOS},
    inference::{
        hf2q_gpu_test_lock,
        models::inkling2_loop::forward::{proof::Tape, Worker},
    },
    serve::api::inkling::GreedyControl,
};
use mlx_native::MlxDevice;
use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

mod cases;
mod projected;
mod recorded;

const PRIME: usize = 1023;
const END: usize = PRIME + 128;
const CONTEXT: usize = 2048;
const C2: &str = "c27d3565c273897c0e0a8c38840da45ee95d2ab0c18a0b79865dbe5c33d4e5d2";
// Public proof fixture only. Never a default/operator credential.
const TEST_KEY: Hash = [0x5d; 32];
const DISK: u64 = 1 << 30;

struct Evidence {
    root: PathBuf,
    log: File,
}

fn file_hash(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut digest)?;
    Ok(hex::encode(digest.finalize()))
}

fn state(t: &Target<'_>, mut record: impl FnMut(Value)) -> Result<Hash> {
    t.state.check(&t.slots, t.cursor)?;
    let layout = Layout::at(t, t.cursor)?;
    let planes = layout.planes(t)?;
    let mut hash = Sha256::new()
        .chain_update(t.state.origin)
        .chain_update(t.prefix_key())
        .chain_update(t.cursor.to_le_bytes());
    let visits = VisitPlan::reference().0;
    for (slot, rows) in planes.chunks_exact(6).enumerate() {
        let (logical, v) = visits
            .iter()
            .enumerate()
            .find(|(_, v)| v.cache_slot as usize == slot)
            .context("missing recovery visit")?;
        let parts: Vec<_> = rows
            .iter()
            .zip(["key", "value", "raw_k", "raw_v", "raw_attn", "raw_ffn"])
            .map(|(row, name)| {
                let bytes: &[u8] = bytemuck::cast_slice(*row);
                hash.update(bytes);
                json!({"name":name,"bytes":bytes.len(),"sha256":hex::encode(Sha256::digest(bytes))})
            })
            .collect();
        record(
            json!({"slot":slot,"logical":logical,"physical":v.physical,"pass":v.pass,
            "global":v.global,"cursor":t.slots[slot].cursor(),"planes":parts,
            "kv_origin":if v.global { 0 } else { t.cursor.saturating_sub(1024) },
            "conv_origin":t.cursor.saturating_sub(4)}),
        );
    }
    Ok(hash.finalize().into())
}

#[derive(Debug, Eq, PartialEq)]
struct Observed {
    state: Hash,
    undo: Hash,
    previous: Option<Hash>,
    tape: String,
    greedy: u32,
}

impl Evidence {
    fn log(&mut self, event: Value) -> Result<()> {
        writeln!(self.log, "{event}")?;
        Ok(())
    }

    fn row(&mut self, case: &str, t: &Target<'_>, row: &Row) -> Result<Observed> {
        ensure!(row.logits.len() == VOCAB, "short Inkling head");
        let path = self.root.join(format!("{case}.safetensors"));
        let mut tape = Tape::default();
        tape.add("target", "logits", &row.logits, safetensors::Dtype::F32);
        for (tap, values) in [5, 23, 41, 48].into_iter().zip(&row.captures) {
            tape.add(
                "target",
                &format!("capture/{tap}"),
                values,
                safetensors::Dtype::F32,
            );
        }
        tape.write(&path)?;
        let tape = file_hash(&path)?;
        let mut visits = Vec::with_capacity(48);
        let state = state(t, |visit| visits.push(visit))?;
        let greedy = row.greedy() as u32;
        let undo = Hash::from(Sha256::digest(bytemuck::cast_slice::<u16, u8>(
            &t.state.undo,
        )));
        self.log(
            json!({"stage":"row", "case":case, "position":t.position(),"greedy":greedy,
            "tape":path.file_name().unwrap().to_string_lossy(),"tape_sha256":tape,
            "prefix":hex::encode(t.prefix_key()),"state_sha256":hex::encode(state),
            "undo_sha256":hex::encode(undo),"previous":t.state.previous.map(hex::encode),
            "visits":visits,"observed":t.observe()?}),
        )?;
        Ok(Observed {
            state,
            tape,
            greedy,
            undo,
            previous: t.state.previous,
        })
    }
}

fn retrieval(tok: &InklingTokenizer) -> Result<(String, Vec<u32>)> {
    let notes = (0..300)
        .map(|i| format!("Note {i}: cedar.\n"))
        .collect::<String>();
    let filler = tok.ordinary(&notes)?;
    let render = |s: &str| -> Result<_> {
        let text =
            format!("The cedar receipt is R700051.\n{s}\nReturn only the cedar receipt code.");
        let chat = json!({"model":REPO,"reasoning_effort":"none","temperature":0,"max_tokens":64,
            "messages":[{"role":"user","content":text}]});
        let ids = tok
            .render(&serde_json::from_str(&chat.to_string())?, &[])?
            .ids;
        Ok((chat.to_string(), ids))
    };
    let center = END - render("")?.1.len();
    for n in center - 8..=center + 8 {
        let prefix = String::from_utf8(tok.decode_bytes(&filler[..n])?)?;
        if tok.ordinary(&prefix)? == filler[..n] {
            let request = render(&prefix)?;
            if request.1.len() == END {
                return Ok(request);
            }
        }
    }
    anyhow::bail!("unable to construct exact H prompt")
}

fn chunks(ids: &[u32], mut run: impl FnMut(&[u32]) -> Result<Row>) -> Result<Row> {
    let mut last = None;
    for part in ids.chunks(16) {
        last = Some(run(part)?);
    }
    last.context("empty replay suffix")
}

fn visible(tok: &InklingTokenizer, generated: &[u32]) -> Result<String> {
    use crate::core::inkling_encoding::{Channel, Event, Output, Parser};
    let mut parser = Parser::new(tok, 0);
    let mut text = String::new();
    parser.feed(generated, |event| {
        if let Event::Complete {
            message: Output::Content(Channel::Text, span),
            ..
        } = event
        {
            text.push_str(&span);
        }
    })?;
    parser.finish()?;
    ensure!(generated.last() == Some(&EOS), "incomplete greedy reply");
    Ok(text)
}

fn wrapped(
    e: &mut Evidence,
    control: GreedyControl,
    cold: &mut Target<'_>,
    lane: &mut Target<'_>,
) -> Result<()> {
    let tok = control.tokenizer();
    let (request, ids) = retrieval(tok)?;
    let mut select_cold = control.decoder(request.as_bytes(), CONTEXT, &ids)?;
    let mut select_restored = control.decoder(request.as_bytes(), CONTEXT, &ids)?;
    let (prefix, suffix) = ids.split_at(PRIME);
    e.log(
        json!({"stage":"input","request":serde_json::from_str::<Value>(&request)?,"ids":ids,
        "prefix":PRIME,"suffix":suffix.len(),"chunk":16,"context":CONTEXT,
        "feedback":"S2 greedy through EOS, effort none, budget 64","expected":"R700051"}),
    )?;
    // Independent, uninterrupted cold state. No restore/trim, seeded rows,
    // retained prefill or logits from this lane enter the candidate.
    let start = Instant::now();
    let row = chunks(prefix, |part| cold.prefill(part))?;
    let prefix_time = start.elapsed();
    let cold_prime = e.row("cold-prime", cold, &row)?;
    let start = Instant::now();
    let mut row = chunks(suffix, |part| cold.prefill(part))?;
    let elapsed = prefix_time + start.elapsed();
    let reference = e.row("cold-head", cold, &row)?;
    let mut continuation = Vec::new();
    // Capture unmasked logits and their raw winner before S2 consumes the row.
    let mut sampled = Vec::new();
    for i in 0..64 {
        let id = select_cold(&mut row.logits)?;
        sampled.push(id);
        if id == EOS {
            break;
        }
        row = cold.token(id)?;
        continuation.push(e.row(&format!("cold-next-{i}"), cold, &row)?);
    }
    let (&unconsumed, feedback) = sampled.split_last().context("missing recovery reply")?;
    ensure!(unconsumed == EOS, "missing recovery EOS");
    e.log(
        json!({"stage":"cold","prompt":END,"cached":0,"prefill_ns":elapsed.as_nanos(),
        "feedback":feedback,"unconsumed":unconsumed,"decoded_bytes":tok.decode_bytes(&sampled)?}),
    )?;

    let directory = e.root.join("durable");
    let mut owner = Recovery::new(lane)?;
    owner.attach(Archive::open(&directory, DISK, TEST_KEY)?);
    let mut turn = owner.resume(lane, Some("cedar"), prefix)?;
    assert_eq!(turn.cached(), 0);
    let row = chunks(prefix, |part| turn.prefill(part))?;
    assert_eq!(e.row("independent-prime", turn.target, &row)?, cold_prime);
    turn.retain(prefix)?;
    let commit = turn.finish(&[])?;
    e.log(
        json!({"stage":"prime_commit","commit":commit,"disk_budget":DISK,
        "archive":"durable", "proof_key_hex":hex::encode(TEST_KEY), "session":"cedar"}),
    )?;
    assert!(commit.persisted);
    // Cross the local wrap, cancel, then rewind the compact in-memory K1.
    // This path must recover even without consulting the backing file.
    let mut interrupted = owner.resume(lane, Some("cedar"), &ids)?;
    assert_eq!(interrupted.cached(), PRIME);
    let row = interrupted.prefill(&suffix[..4])?;
    let crossed = e.row("wrapped-live", interrupted.target, &row)?;
    drop(interrupted);
    let mut retry = owner.resume(lane, Some("cedar"), &ids)?;
    assert_eq!(
        (retry.receipt().source, retry.cached()),
        (Source::Ancestor, PRIME)
    );
    assert_eq!(state(retry.target, |_| {})?, cold_prime.state);
    let row = retry.prefill(&suffix[..4])?;
    assert_eq!(e.row("wrapped-rewind", retry.target, &row)?, crossed);
    e.log(json!({"stage":"compact_rewind","receipt":retry.receipt()}))?;
    drop(retry);
    let durable_end = PRIME + 1;
    cases::empty_frame(e, &mut owner, lane, &ids[..durable_end])?;
    drop(owner);
    // Independently compute the newer prompt the successful turn persisted.
    // Leave `cold`'s later writes intact so restoration must replace them.
    lane.reset()?;
    let row = chunks(&ids[..durable_end], |part| lane.prefill(part))?;
    let durable = e.row("cold-durable-prompt", lane, &row)?;
    // Fresh archive and owner, a *different* physical slot containing later
    // writes. A successful restore must replace every local/conv wrap cell.
    let mut restored = Recovery::new(cold)?;
    restored.attach(Archive::open(&directory, DISK, TEST_KEY)?);
    let resume = Instant::now();
    let mut turn = restored.resume(cold, Some("cedar"), &ids)?;
    let resume_ns = resume.elapsed().as_nanos();
    e.log(json!({"stage":"restore","receipt":turn.receipt(),"elapsed_ns":resume_ns}))?;
    assert_eq!(
        (turn.receipt().source, turn.cached()),
        (Source::Disk, durable_end)
    );
    assert_eq!(state(turn.target, |_| {})?, durable.state);
    let begin = Instant::now();
    let mut row = chunks(&ids[turn.cached()..], |part| turn.prefill(part))?;
    let suffix_ns = begin.elapsed().as_nanos();
    assert_eq!(e.row("restored-head", turn.target, &row)?, reference);
    turn.retain(&ids)?;
    for (i, expected) in continuation.iter().enumerate() {
        assert_eq!(select_restored(&mut row.logits)?, feedback[i]);
        row = turn.token(feedback[i])?;
        assert_eq!(
            e.row(&format!("restored-next-{i}"), turn.target, &row)?,
            *expected
        );
    }
    assert_eq!(select_restored(&mut row.logits)?, unconsumed);
    let commit = turn.finish(&sampled)?;
    assert_eq!(commit.cursor, END + feedback.len());
    e.log(
        json!({"stage":"restored","suffix_ns":suffix_ns,"commit":commit,
        "feedback":feedback,"unconsumed":unconsumed}),
    )?;
    let mut more = ids;
    more.extend_from_slice(&sampled);
    let mut tail = restored.resume(cold, Some("cedar"), &more)?;
    assert_eq!(
        (tail.receipt().source, tail.cached()),
        (Source::Live, END + feedback.len())
    );
    let next = tail.prefill(&more[tail.cached()..])?;
    e.row("live-followup", tail.target, &next)?;
    e.log(json!({"stage":"live-followup","receipt":tail.receipt(),"ids":more}))?;
    let text = visible(tok, &sampled)?;
    e.log(json!({"stage":"reply","text":text,"ids":sampled,"exact":text.trim()=="R700051"}))?;
    ensure!(text.trim() == "R700051", "wrong cedar receipt: {text:?}");
    Ok(())
}

#[test]
#[ignore = "exclusive Metal, authenticated H assets and C2, fresh HF2Q_INKLING_G3"]
fn converted_recovery() -> Result<()> {
    let _guard = hf2q_gpu_test_lock();
    let root = PathBuf::from(env::var("HF2Q_INKLING_G3")?);
    ensure!(
        root.read_dir()?.next().is_none(),
        "output directory must be empty"
    );
    let log = File::create_new(root.join("recovery.jsonl"))?;
    let mut evidence = Evidence { root, log };
    if let Some(recording) = env::var_os("HF2Q_INKLING_G3_RECORDING") {
        return recorded::run(&mut evidence, Path::new(&recording));
    }
    let model = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let source = PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let tok = InklingTokenizer::load(&source)?;
    let d = MlxDevice::new()?;
    let worker = Worker::new(&d);
    let mut lanes = Target::load_lanes(&worker, &model, CONTEXT, 2)?;
    let mut a = lanes.pop().unwrap();
    let mut b = lanes.pop().unwrap();
    evidence.log(
        json!({"stage":"placement","model":a.identity(),"arithmetic":Target::ARITHMETIC,
        "source":REVISION,"source_numeric":false,"qualified":false,"admission":a.admission(),
        "binary_sha256":file_hash(&env::current_exe()?)?,"observed":a.observe()?}),
    )?;
    ensure!(
        a.identity() == C2,
        "G3 proof requires the accepted H C2 generation"
    );
    let pool = Rc::downgrade(&a.state.pool);
    cases::negative_images(&mut evidence, &mut a)?;
    cases::bridges(&mut evidence, &tok, &mut a, &mut b)?;
    projected::exercise(&mut evidence, &mut a)?;
    a.reset()?;
    b.reset()?;
    wrapped(&mut evidence, GreedyControl::new(tok)?, &mut a, &mut b)?;
    assert_eq!(a.state.pool.available.get(), 2);
    drop((a, b));
    ensure!(pool.upgrade().is_none(), "leaked Inkling recovery lease");
    ensure!(
        crate::inference::device_settle::take_thread_unsettled().is_none(),
        "unsettled G3 queue"
    );
    let ledger = crate::serve::resident_memory::process().total();
    evidence.log(json!({"stage":"released", "ledger":ledger}))?;
    assert_eq!(ledger, 0);
    Ok(())
}
