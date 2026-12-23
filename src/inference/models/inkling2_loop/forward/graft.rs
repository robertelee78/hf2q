//! ADR-070 I3, developer-only. An untrained ordinary-prefill capture, not
//! model admission, a trained artifact, or evidence of behavioral efficacy.
//! F3s region ordinal = logical application; `[layer, visit]` = physical
//! weight index and zero-based logical application (NOT pass or cache slot).
mod export;
mod negatives;
mod oracle;

use super::{Target, Visit, VisitPlan, Worker};
use crate::arch::entries::inkling2_loop::{REPO, REVISION};
use crate::core::bounded_file::read_bounded_regular_nofollow;
use crate::core::inkling_encoding::{InklingTokenizer, ORDINARY};
use crate::inference::graft::reader::envelope;
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const REGISTRATION: &str =
    "https://github.com/robertelee78/hf2q/issues/1085#issuecomment-7712300626";
const INPUT: &str =
    "For arithmetic questions, spell the result in uppercase English words, with no punctuation.";
const C2: &str = "c27d3565c273897c0e0a8c38840da45ee95d2ab0c18a0b79865dbe5c33d4e5d2";
const B2: &str = "inkling2-a566b244-pdecode-t-eager-cpu-v1";
const SEAL: &str = "c754aa40f8d50b24e84907ca337be2ece6c7eed57c0d33902077bd948419d36a";
const LOCK: &str = "b72ee0cbb7a172ac4dfbef6c96be12ddc2a1e6ae707acf16ae4b24199724a72a";
const ORACLE: &str = "2572026ebe118a6e51cc0bb32fcd5ee9f3352e68856a4336809550f251c76078";
const COORDINATES: &str = "inkling2.signed-relative.live0.conv-zero.v1";
const ROW: usize = 8 * 128;

fn sha(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn input() -> Result<Vec<u32>> {
    let gates = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/fixtures/adr070-gates.json"
    ));
    let hub = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/research/adr070-hub-lock.json"
    ));
    let reference = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/fixtures/adr070-oracle.json"
    ));
    ensure!(
        sha(gates) == SEAL && sha(hub) == LOCK && sha(reference) == ORACLE,
        "I3 source lock"
    );
    let lock: Value = serde_json::from_slice(hub)?;
    ensure!(
        lock["target"]["repo"] == REPO
            && lock["target"]["revision"] == REVISION
            && Target::ARITHMETIC == B2
            && envelope::SPEC_VERSION == 2,
        "wrong I3 checkpoint, arithmetic or envelope"
    );
    let root = PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let tokenizer = InklingTokenizer::load(&root)?;
    let ids = tokenizer.ordinary(INPUT)?;
    ensure!(
        (1..=INPUT.len()).contains(&ids.len())
            && ids.iter().all(|&id| id < ORDINARY)
            && tokenizer.decode_bytes(&ids)? == INPUT.as_bytes(),
        "expected one reversible ordinary H run"
    );
    Ok(ids)
}

// Hash the compact JSON encoding of this fixed record. The H source lock
// includes config, processor, tokenizer.json, controls and byte ranks. Bind
// the exact C2 identity in quant_lane as well, not just in a sidecar.
fn recipe(ids: &[u32]) -> Value {
    json!({
        "schema":"hf2q.inkling2.i3.prefill.v1", "registration":REGISTRATION,
        "source":{"repo":REPO, "revision":REVISION, "lock_sha256":LOCK,
            "license":"Apache-2.0", "acceptable_use":"https://thinkingmachines.ai/model-acceptable-use-policy/"},
        "c2_text_identity":C2, "profile":"inkling2-source-preserved", "arithmetic":B2,
        "oracle_sha256":ORACLE, "gates_sha256":SEAL,
        "source_numeric":false, "qualified":false, "trained":false,
        "input":{"ascii":INPUT, "sha256":sha(INPUT.as_bytes()), "ids":ids,
            "origin":"authored for hf2q; Apache-2.0 OR MIT", "encoding":"single ordinary H run; no template or controls"},
        "capture":"serial G2 from empty; post-write BF16 K,V; exact F32-LE [row,8,128]; ordinal K then V",
        "allocation":"one per logical visit; owner [physical,logical]; no aliases; immutable bank then disjoint live rows",
        "coordinates":COORDINATES, "positions":(-(ids.len() as i32)..0).collect::<Vec<_>>(),
        "live":"text and each projected image token advance a common cursor from 0; no offset or RoPE",
        "visibility":"unindexed; age=live-fabricated; local expires at age 1024 without reinsertion; global never expires",
        "relative":"BF16 relative profile[age] for ages 0..1023, zero beyond; global Q and relative scale 1+0.1*ln(max(1,(live+1)/8192)) after clip",
        "attention":"original Q/relative learned-scale L2 clips sqrt(512)/8; post-convolution unscaled K clip, unweighted V RMS; no re-normalization; one live sink logit without V, original sigmoid output gate",
        "convolution":"zero inherited history for K,V,attention output,FFN output; live writes only"
    })
}

fn config_digest(ids: &[u32]) -> Result<String> {
    Ok(sha(&serde_json::to_vec(&recipe(ids))?))
}

fn visit_record(logical: usize, v: Visit) -> Value {
    json!({"logical":logical, "physical":v.physical, "pass":v.pass,
        "slot":v.cache_slot, "global":v.global})
}

fn read(root: &Path, file: &str, limit: u64) -> Result<Vec<u8>> {
    read_bounded_regular_nofollow(&root.join(file), limit)?
        .with_context(|| format!("invalid I3 {file}"))
}

fn run(root: &Path, log: &mut File) -> Result<()> {
    let ids = input()?;
    writeln!(log, "{}", json!({"input":recipe(&ids)}))?;
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut lanes = Target::load_lanes(&worker, &path, ids.len(), 2)?;
    let [capture, replay] = lanes.as_mut_slice() else {
        anyhow::bail!("missing I3 lane")
    };
    ensure!(
        capture.identity() == C2 && replay.identity() == C2,
        "I3 requires registered C2"
    );
    writeln!(
        log,
        "{}",
        json!({"placement":capture.admission(),"device":device.metal_device().name()})
    )?;
    let start = Instant::now();
    let last = capture.prefill(&ids)?.greedy();
    let prefill = start.elapsed();
    let digest = export::write(root, capture, &ids)?;
    writeln!(
        log,
        "{}",
        json!({"prefill_ns":prefill.as_nanos(), "capture_export_ns":start.elapsed().as_nanos(),
        "content_sha256":digest,"last_top1":last,"post_capture":capture.observe()?})
    )?;
    let start = Instant::now();
    let replay_sha = oracle::replay(root, log, replay, &ids)?;
    writeln!(
        log,
        "{}",
        json!({"replay_sha256":replay_sha,"replay_ns":start.elapsed().as_nanos(),
        "post_replay":replay.observe()?})
    )?;
    ensure!(
        capture.prefix_key() == replay.prefix_key(),
        "different G2 inputs"
    );
    drop(lanes);
    let report = oracle::audit(root, &ids, &replay_sha, log)?;
    writeln!(log, "{report}")?;
    eprintln!("{report}");
    Ok(())
}

#[test]
#[ignore = "reserved Metal device, authenticated H tokenizer and verified C2 descriptor"]
fn produce_and_replay() -> Result<()> {
    let root = PathBuf::from(std::env::var("HF2Q_INKLING_GRAFT")?);
    if !root.exists() {
        fs::create_dir(&root)?;
    }
    ensure!(
        fs::symlink_metadata(&root)?.is_dir() && fs::read_dir(&root)?.next().is_none(),
        "I3 output must be a fresh directory"
    );
    let mut log = File::create_new(root.join("events.jsonl"))?;
    let result = run(&root, &mut log);
    if let Err(error) = &result {
        writeln!(
            log,
            "{}",
            json!({"passed":false,"error":format!("{error:#}")})
        )?;
    }
    result
}

/// Independent offline check. Supply the replay digest retained from the
/// trusted run, never a hash obtained from the bank or its sidecar.
#[test]
#[ignore = "H tokenizer, saved I3 directory and independently retained replay SHA256"]
fn reload_from_replay() -> Result<()> {
    let root = PathBuf::from(std::env::var("HF2Q_INKLING_GRAFT")?);
    let expected = std::env::var("HF2Q_INKLING_GRAFT_REPLAY_SHA256")?;
    let report = oracle::audit(&root, &input()?, &expected, &mut std::io::stdout().lock())?;
    eprintln!("{report}");
    Ok(())
}
