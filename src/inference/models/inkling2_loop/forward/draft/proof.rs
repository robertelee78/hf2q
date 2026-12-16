use super::*;
use crate::arch::entries::inkling2_loop::REVISION;
use crate::convert::arch::inkling2_loop::catalog::{catalog, Component};
use crate::core::inkling_encoding::{asset_lock, InklingTokenizer};
use crate::core::split_artifact::{resolve_split_bundle, INKLING_PROFILE};
use serde_json::{json, Value};
use std::{
    env,
    fs::{self, File},
    io::Write,
    path::PathBuf,
};

const SHORT: usize = 5;
const LONG: usize = WINDOW + 3;
const VISITS: [[u32; 3]; 3] = [[5, 0, 5], [11, 2, 29], [17, 3, 47]];

fn refused<T>(result: Result<T>, reason: &str) -> Result<String> {
    let error = result.err().context("accepted invalid DSpark input")?;
    let text = format!("{error:#}");
    ensure!(text.contains(reason), "expected {reason}, got {text}");
    Ok(text)
}

fn negatives(names: &[&str]) -> Result<Value> {
    weights::inventory(names.iter().copied())?;
    let missing = names
        .iter()
        .copied()
        .filter(|name| *name != "mtp.blk.1.self_attn.k_proj_ctx.weight");
    let tokenizer = asset_lock("tiktoken/tokenizer.model")["sha256"]
        .as_str()
        .unwrap();
    weights::check_pair(REVISION, REVISION, tokenizer, INKLING_PROFILE)?;
    let mut wrong = VISITS;
    wrong[1][2] = 23;
    Ok(json!({
        "missing":refused(weights::inventory(missing), "missing mtp.blk.1.self_attn.k_proj_ctx.weight")?,
        "duplicate":refused(weights::inventory(names.iter().copied().chain([names[0]])), "repeated")?,
        "slot_for_logical":refused(weights::check_capture(&[5,29,47,48], &VISITS), "logical")?,
        "logical_for_slot":refused(weights::check_capture(&TAPS, &wrong), "logical")?,
        "revision":refused(weights::check_pair(REVISION, "foreign", tokenizer, INKLING_PROFILE), "revision")?,
        "tokenizer":refused(weights::check_pair(REVISION, REVISION, "different", INKLING_PROFILE), "tokenizer")?,
        "profile":refused(weights::check_pair(REVISION, REVISION, tokenizer, "Q8_0"), "value mode")?,
        "head":refused(weights::check_shared(DType::F32, &[PADDED, WIDTH]), "precision")?,
        "vocabulary":refused(weights::check_shared(DType::BF16, &[VOCAB, WIDTH]), "extent")?,
    }))
}

#[test]
fn wrong_visit_companion_and_incomplete_global_catalog_fail_closed() -> Result<()> {
    let c = catalog();
    let names: Vec<_> = c
        .values()
        .filter(|x| x.component == Component::Mtp)
        .map(|x| x.destination.as_str())
        .collect();
    negatives(&names)?;
    Ok(())
}

fn diagnostic() -> Trace {
    Trace {
        path: String::new(),
        tape: Some(Default::default()),
    }
}

fn capture(
    lane: &mut Bundled<'_>,
    row: Row,
    out: &Path,
    name: &str,
    events: &mut File,
) -> Result<Proposal> {
    let key = lane.prefix_key();
    let anchor = row.greedy() as u32;
    let mut trace = diagnostic();
    let block = lane.run(anchor, &mut trace)?;
    trace
        .tape
        .unwrap()
        .write(&out.join(format!("{name}.safetensors")))?;
    assert_eq!(block.prefix_key, key);
    assert_eq!(block.anchor, anchor);
    assert_eq!(lane.prefix_key(), key);
    for (id, logits) in block.tokens.iter().zip(&block.logits) {
        assert_eq!(logits.len(), VOCAB);
        assert!((*id as usize) < VOCAB);
    }
    writeln!(
        events,
        "{}",
        json!({
            "stage":name,"committed":lane.position(),"prefix":hex::encode(key),
            "target_prefix":hex::encode(lane.target.prefix_key()),
            "anchor":anchor,"tokens":block.tokens,"observed":lane.target.observe()?,
        })
    )?;
    Ok(block)
}

#[test]
#[ignore = "exclusive Metal device, authenticated H C2 and source, fresh HF2Q_INKLING_DRAFT"]
fn converted_bundled_draft() -> Result<()> {
    let out = PathBuf::from(env::var("HF2Q_INKLING_DRAFT")?);
    if !out.exists() {
        fs::create_dir(&out)?;
    }
    ensure!(
        out.read_dir()?.next().is_none(),
        "expected fresh DSpark output directory"
    );
    let mut events = File::create_new(out.join("events.jsonl"))?;
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let source = PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let tokenizer = InklingTokenizer::load(&source)?;
    let prompt: String = (0..300).map(|i| format!("Note {i}: cedar.\n")).collect();
    let ids = tokenizer.ordinary(&prompt)?;
    let tokens = ids.get(..LONG).context("short cedar fixture")?;
    let bundle = resolve_split_bundle(&path)?.context("missing C2 manifest")?;
    let file = mlx_native::GgufFile::from_file(bundle.member("dspark.gguf")?.file.try_clone()?)?;
    let mut refusals = negatives(&file.tensor_names())?;
    drop(file);
    let _lock = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let ledger = crate::serve::resident_memory::process();
    ensure!(ledger.total() == 0, "run the DSpark proof alone");
    let mut lanes = Bundled::load_lanes(&worker, &path, LONG + BLOCK, 2)?;
    let mut lane = lanes.pop().unwrap();
    let mut peer = lanes.pop().unwrap();
    assert!(Rc::ptr_eq(&lane.target.bank, &peer.target.bank));
    let report = lane.target.admission().context("missing cohort lease")?;
    let charge = report.plan.charge;
    assert!(report.plan.bundled);
    assert_eq!(ledger.total(), charge);
    assert_eq!(
        lane.target.identity(),
        bundle.manifest().text.identity_sha256
    );
    writeln!(
        events,
        "{}",
        json!({
            "stage":"placed", "schema":"hf2q.adr070.d1.v1", "source_numeric":false,"qualified":false,
            "binding":lane.model().binding,"manifest":bundle.manifest(),"tokens":tokens,"admission":report,
            "observed":lane.target.observe()?, "device":device.metal_device().name(),
        })
    )?;
    for (name, buffer) in [
        ("folded", &lane.model().markov.folded),
        ("bias", &lane.model().markov.bias),
    ] {
        let mut file = File::create_new(out.join(format!("{name}.bf16")))?;
        file.write_all(bytemuck::cast_slice(buffer.as_logical_slice::<u16>()?))?;
    }
    refusals["empty"] = json!(refused(lane.propose(0), "empty")?);
    refusals["invalid_span"] = json!(refused(lane.prefill(&[1, VOCAB as u32]), "invalid")?);
    assert_eq!(lane.position(), 0);
    let mut taps = File::create_new(out.join("target-taps.f32"))?;
    let mut peer_key = None;
    for (i, &token) in tokens.iter().enumerate() {
        let case = match i + 1 {
            SHORT => Some("short"),
            LONG => Some("long"),
            _ => None,
        };
        let mut trace = if case.is_some() {
            diagnostic()
        } else {
            Trace::default()
        };
        let (captures, logits) = lane.advance(token, case.is_some(), &mut trace)?;
        for row in &captures {
            taps.write_all(bytemuck::cast_slice(row))?;
        }
        if let Some(name) = case {
            trace
                .tape
                .unwrap()
                .write(&out.join(format!("{name}-target.safetensors")))?;
            let block = capture(
                &mut lane,
                Row {
                    captures,
                    logits: logits.unwrap(),
                },
                &out,
                name,
                &mut events,
            )?;
            if i + 1 == SHORT {
                refusals["padded_anchor"] = json!(refused(lane.propose(VOCAB as u32), "anchor")?);
                let row = peer.prefill(&tokens[..SHORT])?;
                let replay = peer.propose(row.greedy() as u32)?;
                assert_eq!(block.prefix_key, replay.prefix_key);
                assert_eq!(block.tokens, replay.tokens);
                assert_eq!(block.logits, replay.logits);
                peer_key = Some(peer.prefix_key());
            }
        }
    }
    let before = lane.prefix_key();
    refusals["overrun"] = json!(refused(lane.prefill(&[1; BLOCK + 1]), "exhausted")?);
    assert_eq!(lane.prefix_key(), before);
    lane.token(tokens[0])?;
    refusals["partial_block"] = json!(refused(lane.propose(0), "block context")?);
    assert_eq!(peer_key, Some(peer.prefix_key()));
    let mut pipelines = json!({});
    for name in [
        "deepseek41_projection_control",
        "deepseek41_projection_bf16",
    ] {
        pipelines[name] = json!(worker.registry.borrow().pipeline_identity(name)?);
    }
    drop(lane);
    assert_eq!(ledger.total(), charge);
    drop(peer);
    writeln!(
        events,
        "{}",
        json!({
            "stage":"released", "refusals":refusals,"pipelines":pipelines,
            "ledger":ledger.total(), "sample":admission::Sample::read(&device)?,
        })
    )?;
    assert_eq!(ledger.total(), 0);
    Ok(())
}
