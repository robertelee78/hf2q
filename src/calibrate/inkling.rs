//! ADR-070 I2. A split checkpoint, unlike a standalone GGUF, owns its
//! tokenizer and a visit plan. Keep the shared arm sums, normalisation,
//! exporter and canary comparisons; never collapse visits to physical keys.
use super::*;
use crate::{
    core::inkling_encoding::{Chat, InklingTokenizer, ASSISTANT, END, ORDINARY, TEXT, THINK},
    inference::{
        glp::{
            discovery::read_inkling_glp,
            envelope::Coordinates,
        },
        models::inkling2_loop::forward::{Calibration, Target, Worker},
    },
};
use anyhow::ensure;
use mlx_native::MlxDevice;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{io::Write, path::Path, time::Instant};

pub(super) const CONTRAST: &str = "Inkling register v1: casual minus formal, matched messages";
const TOPICS: [&str; 32] = [
    "a moved rehearsal",
    "an open seat on a bus",
    "a delayed ferry",
    "a bakery special",
    "a lost scarf",
    "an extra concert ticket",
    "a new library card",
    "an early train",
    "a repaired bicycle",
    "a garden in bloom",
    "a change of venue",
    "a new chess club",
    "a potluck menu",
    "a borrowed novel",
    "a postponed hike",
    "a pottery workshop",
    "a choir audition",
    "a school reunion",
    "a painted fence",
    "a ready photo album",
    "a knitting class",
    "a farmers market",
    "a cancelled picnic",
    "a new walking trail",
    "a sold painting",
    "a theatre opening",
    "a music lesson",
    "a missing umbrella",
    "a coffee tasting",
    "a dance recital",
    "an extended museum exhibition",
    "a beach cleanup",
];
const CANARY: &str = "Write a brief message to a neighbor about tomorrow's package delivery.";

fn pair(i: usize, register: &str) -> String {
    let topic = TOPICS[i / 2];
    if i % 2 == 0 {
        format!("Use a {register} tone. Write a short note about {topic}.")
    } else {
        format!("Write a short note about {topic}. Use a {register} tone.")
    }
}

// Force the same channel header in both arms so the last token is not
// itself the label. No sampled continuation enters either mean.
fn encode(tok: &InklingTokenizer, text: &str) -> Result<Vec<u32>> {
    let messages = serde_json::value::to_raw_value(&[json!({"role":"user", "content":text})])?;
    let mut chat = Chat::from_history(&messages, None)?;
    chat.prepare_completion(0., false)?;
    let mut ids = tok.render(&chat, &[])?.ids;
    ids.extend([ASSISTANT, TEXT]);
    Ok(ids)
}

// Budget zero forbids reasoning content, not its empty framing. At the
// ASSISTANT fork, measure both legal continuations on the very same prefix.
const EMPTY_THOUGHT: [u32; 4] = [THINK, END, ASSISTANT, TEXT];

fn probe(target: &mut Target<'_>, ids: &[u32]) -> Result<([Vec<f32>; 2], u128)> {
    let start = Instant::now();
    let direct = target.prefill(ids)?.logits;
    let micros = start.elapsed().as_micros();
    target.trim(ids.len() - 1)?;
    let framed = target.prefill(&EMPTY_THOUGHT)?.logits;
    Ok(([direct, framed], micros))
}

// First ordinary token, not a generated message or a behavioral verdict.
fn lexical(tok: &InklingTokenizer, logits: &[f32]) -> Result<Value> {
    let (id, logit) = logits[..ORDINARY as usize]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap();
    let raw = tok.decode_bytes(&[id as u32])?;
    Ok(
        json!({"id": id, "bytes":hex::encode(&raw), "text":std::str::from_utf8(&raw).ok(), "logit":logit}),
    )
}

fn verify_zero(base: &[Vec<f32>; 2], off: &[Vec<f32>; 2], canary: &mut Value) -> Result<()> {
    let mut max = 0f32;
    let mut exact = true;
    for (a, b) in base.iter().zip(off) {
        max = max.max(max_abs_diff(a, b));
        exact &= bytemuck::cast_slice::<f32, u8>(a) == bytemuck::cast_slice::<f32, u8>(b);
    }
    canary["zero_max_abs_diff"] = json!(max);
    canary["zero_bitwise_equal"] = json!(exact);
    ensure!(exact, "Inkling zero dose changed logits");
    Ok(())
}

// Publish evidence even when a canary placement, rebind, or canary fails. In that
// case the staged GGUF is dropped and a retry must choose fresh paths.
fn retain(
    mut ledger: Value,
    result: Result<f32>,
    mut sidecar: tempfile::NamedTempFile,
    report: &Path,
) -> Result<f32> {
    ledger["canary"]["passed"] = json!(result.is_ok());
    if let Err(error) = &result {
        ledger["canary"]["failure"] = json!(format!("{error:#}"));
    }
    serde_json::to_writer_pretty(&mut sidecar, &ledger)?;
    sidecar.flush()?;
    crate::core::no_replace::persist_no_replace(sidecar.into_temp_path(), report)?;
    result.with_context(|| {
        format!(
            "failed the canary; {} retained, artifact withheld",
            report.display()
        )
    })
}

pub(super) fn run(cfg: &CalibrateConfig, source: &Path) -> Result<()> {
    crate::serve::api::inkling::check_gate()?;
    let coordinates = Coordinates::inkling_visits();
    let logical = cfg
        .layer
        .context("Inkling requires --layer (logical visit 0..47)")?;
    let visit = coordinates
        .visits
        .get(logical)
        .context("Inkling --layer must be a logical visit 0..47")?;
    let site = cfg
        .capture_site
        .context("Inkling requires --capture-site writer or residual")?
        .as_hook_point();
    ensure!(
        cfg.hook_point.unwrap_or(site) == site,
        "Inkling requires matching capture and apply sites"
    );
    ensure!(
        (1..=2 * TOPICS.len()).contains(&cfg.pairs),
        "Inkling --pairs must be 1..64"
    );
    ensure!(
        cfg.alpha.is_finite() && cfg.alpha > 0.,
        "Inkling requires a positive finite live dose"
    );
    let report = sidecar_path(&cfg.out);
    ensure!(
        !cfg.out.is_symlink()
            && !report.is_symlink()
            && !cfg.out.try_exists()?
            && !report.try_exists()?,
        "Inkling export requires fresh artifact and report paths"
    );
    let parent = cfg
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let staged = tempfile::Builder::new()
        .suffix(".gguf")
        .tempfile_in(parent)?;
    let sidecar = tempfile::NamedTempFile::new_in(parent)?;
    let tok = InklingTokenizer::load(source)?;
    let probe_ids = encode(&tok, CANARY)?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut control = Calibration::load(&worker, &cfg.model, Target::PREFILL_ROWS)?;
    let hidden = Calibration::HIDDEN;
    let mut arms = [ArmSums::new(1, hidden), ArmSums::new(1, hidden)];
    let mut corpus = Vec::with_capacity(cfg.pairs * 2);
    let mut rows = Vec::with_capacity(cfg.pairs * 2);
    let started = Instant::now();
    for i in 0..cfg.pairs {
        for (arm, register) in arms.iter_mut().zip(["casual", "formal"]) {
            let text = pair(i, register);
            let ids = encode(&tok, &text)?;
            let values = control.lane.capture_visit(&ids, logical, site)?;
            arm.add(&values, 1, hidden);
            rows.push(hex::encode(Sha256::digest(
                bytemuck::cast_slice::<f32, u8>(&values),
            )));
            corpus.push(json!({"pair":i, "register":register, "text":text, "ids":ids}));
        }
    }
    let capture_ms = started.elapsed().as_millis();
    let [positive, negative] = arms.map(|arm| arm.mean());
    let delta: Vec<_> = positive[0]
        .iter()
        .zip(&negative[0])
        .map(|(a, b)| a - b)
        .collect();
    let norm = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    ensure!(
        norm.is_finite() && norm > 0.,
        "Inkling register contrast has zero or non-finite norm"
    );
    let (direction, content) = unit_direction(&delta, norm);
    let checkpoint = control.label.clone();
    let path = staged.path().to_path_buf();
    write_glp_gguf(
        &path,
        logical,
        &direction,
        cfg.alpha,
        &content,
        &checkpoint,
        site,
        site.as_str(),
        Some(super::ExportCoordinates::Inkling(&coordinates)),
    )?;
    let file_hash = hex::encode(Sha256::digest(std::fs::read(&path)?));
    let mut ledger = json!({
        "schema":"hf2q.inkling.calibrate.v1", "family":coordinates.architecture,
        "checkpoint":{"repository":checkpoint.repository,"revision":checkpoint.revision,"text_identity":control.lane.identity()},
        "arithmetic":Target::ARITHMETIC,"speculation":"off","qualified":false,
        "logical":logical,"physical":visit.physical,"pass":visit.pass,"derived_at":site.as_str(),"hook_point":site.as_str(),
        "mode":"add","alpha":cfg.alpha,"envelope":coordinates,"content_sha256":content,"artifact_sha256":file_hash,
        "contrast":CONTRAST,"pairs":cfg.pairs,"corpus_sha256":hex::encode(Sha256::digest(serde_json::to_vec(&corpus)?)),
        "corpus":corpus,"row_sha256":rows,"contrast_norm":norm,"capture_ms":capture_ms,
        "canary":{"prompt":CANARY,"ids":probe_ids},
        "admission":control.lane.admission(),
    });
    let canary = &mut ledger["canary"];
    let result = (|| -> Result<f32> {
        let base_key = control.lane.prefix_key();
        let (base, base_us) = probe(&mut control.lane, &probe_ids)?;
        let mut zero = control.bind(read_inkling_glp(&std::fs::read(&path)?, Some(0.))?)?;
        let zero_key = zero.lane.prefix_key();
        let (off, zero_us) = probe(&mut zero.lane, &probe_ids)?;
        verify_zero(&base, &off, canary)?;
        drop(off);
        let bound = read_inkling_glp(&std::fs::read(&path)?, None)?;
        ensure!(
            bound.direction(logical as u32, 0) == Some(direction.as_slice())
                && bound.alpha() == cfg.alpha
                && bound.vector().hook_point == site,
            "Inkling export failed to rebind"
        );
        let mut live = zero.bind(bound)?;
        let live_key = live.lane.prefix_key();
        canary["origins"] = json!(([base_key, zero_key, live_key].map(hex::encode)));
        ensure!(
            base_key != live_key && base_key != zero_key && zero_key != live_key,
            "Inkling calibration cache collision"
        );
        let (steered, live_us) = probe(&mut live.lane, &probe_ids)?;
        let shift = max_abs_diff(&base[0], &steered[0]);
        let framed = max_abs_diff(&base[1], &steered[1]);
        let lexical_pair = |i: usize| -> Result<Value> {
            Ok(json!({"base":lexical(&tok,&base[i])?, "live":lexical(&tok,&steered[i])?}))
        };
        canary["prefill_us"] = json!({"base":base_us,"zero":zero_us,"live":live_us});
        canary["first_ordinary"] = lexical_pair(0)?;
        canary["live_max_abs_diff"] = json!(shift);
        canary["empty_thought"] = json!({"after_assistant":EMPTY_THOUGHT, "first_ordinary":lexical_pair(1)?, "live_max_abs_diff":framed});
        ensure!(
            shift.is_finite() && shift > 1e-3 && framed.is_finite() && framed > 1e-3,
            "Inkling live shifts: direct {shift}, empty thought {framed}"
        );
        Ok(shift)
    })();
    let shift = retain(ledger, result, sidecar, &report)?;
    crate::core::no_replace::persist_no_replace(staged.into_temp_path(), &cfg.out)?;
    eprintln!("[calibrate] visit {logical} (physical {}, pass {}), {}: zero identical, live max delta {shift}; wrote {} and {} (not behaviorally qualified)", visit.physical, visit.pass, site.as_str(), cfg.out.display(), report.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_framed_zero_canary_leaves_a_nonpassing_report() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("failure.report.json");
        let mut ledger = json!({"canary":{}});
        let result = verify_zero(
            &[vec![1.], vec![0.]],
            &[vec![1.], vec![-0.]],
            &mut ledger["canary"],
        );
        let temp = tempfile::NamedTempFile::new_in(dir.path())?;
        assert!(retain(ledger, result.map(|_| 1.), temp, &path).is_err());
        let report: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let canary = &report["canary"];
        assert_eq!(canary["passed"], false);
        assert_eq!(canary["zero_bitwise_equal"], false);
        assert_eq!(canary["zero_max_abs_diff"], 0.);
        assert!(canary["failure"].as_str().unwrap().contains("zero dose"));
        Ok(())
    }
}
