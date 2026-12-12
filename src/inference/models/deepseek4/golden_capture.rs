//! Opt-in ADR-066 B1 recorder over the existing production model APIs.
//! This is a direct route harness, not evidence of serving-scheduler execution.

mod admission;
mod record;
mod routes;

use std::fs;

use anyhow::{ensure, Result};
use mlx_native::gguf::GgufFile;
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use super::model::Deepseek4Model;
use admission::Settings;
use record::{event, sha, Lane, Recorder};
use routes::{decode, execute, plan, prefill};

fn recovery(
    model: &mut Deepseek4Model,
    tokens: &[u32],
    recorder: &mut Recorder,
    schedule: &mut Vec<Value>,
) -> Result<Vec<Value>> {
    ensure!(
        tokens.len() == 6684,
        "recovery sidepass requires complete agentic prompt"
    );
    let mut cache = model.allocate_cache(9216)?;
    for rows in plan(6676, 2048) {
        let position = cache.position();
        event(schedule, "recovery_prefill", &[0], &[position], &[rows]);
        model.forward_verifier_prefill(&tokens[position..position + rows], &mut cache)?;
    }
    let mut images = Vec::new();
    for position in [6676, 6684] {
        if position == 6684 {
            event(schedule, "recovery_tail", &[0], &[6676], &[8]);
            let entry = schedule.last_mut().unwrap();
            entry["wrapper_dispatch_plan"] = json!(routes::wrapper_dispatch_plan(model, 6676, 8)?);
            entry["plan_evidence"] = json!("source-derived-production-wrapper");
            // Existing short-tail dispatch, rather than an illegal short matrix append.
            model.forward_verifier_prompt(&tokens[6676..], &mut cache)?;
        }
        ensure!(cache.position() == position, "recovery cursor mismatch");
        let bytes = cache.serialize_anchor_image(&cache.snapshot()?, &tokens[..position])?;
        recorder.write(
            &format!("recovery/anchor-{position}.dsimg"),
            &bytes,
            "anchor",
            None,
            if position == 6676 {
                "recovery-6676"
            } else {
                "full-6684"
            },
        )?;
        images.push(
            json!({"position":position,"anchor_sha256":sha(&bytes),"anchor_bytes":bytes.len()}),
        );
    }
    Ok(images)
}

fn capture_run(
    model: &mut Deepseek4Model,
    tokenizer: &Tokenizer,
    settings: &Settings,
    mut recorder: Recorder,
) -> Result<Value> {
    let mut run = execute(model, &settings.tokens, &settings.route)?;
    let mut lanes = Vec::new();
    let mut histories = Vec::new();
    for (id, lane) in run.lanes.iter_mut().enumerate() {
        lanes.push(recorder.lane(id, lane, &settings.tokens, tokenizer, false)?);
        histories.push((
            lane.lead.len(),
            lane.generated.len(),
            lane.evaluated_logits.take(),
        ));
        ensure!(
            lane.cache.position() == settings.tokens.len() + lane.lead.len() + lane.generated.len(),
            "final endpoint cursor mismatch"
        );
    }
    // Keep numerical endpoints on disk, not a second full cache cohort, while
    // independently rerunning the exact history/chunk plan through solo APIs.
    run.lanes.clear();
    let mut twins = Vec::new();
    let mut twin_schedule = Vec::new();
    if matches!(
        settings.route.as_str(),
        "cooperative2" | "cooperative4" | "joint4" | "mixed"
    ) {
        for (id, (lead, generated, evaluated)) in histories.into_iter().enumerate() {
            let cap = match settings.route.as_str() {
                "cooperative2" => 1024,
                "cooperative4" => 512,
                "mixed" if id >= 2 => 256,
                _ => 2048,
            };
            let mut twin = Lane::cold(model)?;
            twin.evaluated_logits = Some(Vec::new());
            prefill(
                model,
                &mut twin,
                id,
                &settings.tokens,
                &plan(settings.tokens.len(), cap),
                false,
                &mut twin_schedule,
                "prefill",
            )?;
            decode(model, &mut twin, id, lead, true, &mut twin_schedule)?;
            decode(model, &mut twin, id, generated, false, &mut twin_schedule)?;
            ensure!(
                twin.evaluated_logits == evaluated,
                "lane {id} intermediate solo logits differ"
            );
            let record = recorder.lane(id, &twin, &settings.tokens, tokenizer, true)?;
            let mut comparable = record.clone();
            comparable.as_object_mut().unwrap().remove("reference_lane");
            ensure!(
                comparable == lanes[id],
                "lane {id} solo transcript/endpoint differs"
            );
            recorder.assert_twin(id)?;
            twins.push(record);
        }
    }
    let recovery = if settings.route == "sequential" && settings.corpus_id == "agentic" {
        recovery(model, &settings.tokens, &mut recorder, &mut run.schedule)?
    } else {
        Vec::new()
    };
    let diagnostic = if settings.mode == "diagnostic" {
        recorder.diagnostics(
            model.cfg.num_hidden_layers as usize,
            model.cfg.hidden_size as usize * model.cfg.hyper_connection_count as usize,
            &run.schedule,
        )?
    } else {
        Vec::new()
    };
    let mut timings = json!({"prefill":run.prefill_ms,"decode":run.decode_ms});
    if settings.route == "mixed" {
        timings["mixed_decode"] = json!(run.mixed_decode_ms);
        timings["mixed_prefill"] = json!(run.mixed_prefill_ms);
    }
    for value in timings.as_object().unwrap().values() {
        ensure!(
            value.as_f64().is_some_and(|v| v.is_finite() && v > 0.0),
            "invalid endpoint timing"
        );
    }
    Ok(
        json!({"payload":{"schedule":run.schedule,"lanes":lanes,"files":recorder.files,
        "twins":twins,"twin_schedule":twin_schedule,"recovery":recovery,"diagnostic":diagnostic},
        "timings_ms":timings}),
    )
}

fn configure_diagnostics(recorder: &Recorder, diagnostic: bool) -> Result<()> {
    if diagnostic {
        let directory = recorder.root.join("diagnostics");
        fs::create_dir(&directory)?;
        std::env::set_var("HF2Q_DEEPSEEK_DUMP_LAYER_DIR", directory);
    }
    Ok(())
}

fn capture() -> Result<()> {
    let settings = Settings::read()?;
    let gguf = GgufFile::open(&settings.model)?;
    let tokenizer = super::tokenizer::build_tokenizer_from_gguf(&gguf)?;
    super::golden_corpus::validate_corpus(&tokenizer, &settings.corpus)?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    fs::create_dir(&settings.output)?;
    let warmup = Recorder::new(&settings.output.join("warmup"))?;
    configure_diagnostics(&warmup, settings.mode == "diagnostic")?;
    let mut model = Deepseek4Model::load_from_gguf(&gguf)?;
    let mut resolved_routes = admission::resolved(&model, settings.mode == "diagnostic")?;
    capture_run(&mut model, &tokenizer, &settings, warmup)?;
    resolved_routes["pipeline_identities"] = admission::pipeline_identities(&model)?;
    fs::remove_dir_all(settings.output.join("warmup"))?;
    let mut runs: Vec<Value> = Vec::new();
    for index in 0..settings.runs {
        let recorder = Recorder::new(&settings.output.join(format!("run-{index}")))?;
        configure_diagnostics(&recorder, settings.mode == "diagnostic")?;
        let run = capture_run(&mut model, &tokenizer, &settings, recorder)?;
        ensure!(
            admission::pipeline_identities(&model)? == resolved_routes["pipeline_identities"],
            "compiled pipeline inventory changed after warmup at run {index}"
        );
        if let Some(first) = runs.first() {
            ensure!(
                first["payload"] == run["payload"],
                "nondeterministic measured payload at run {index}"
            );
        }
        runs.push(run);
    }
    let mut medians = serde_json::Map::new();
    for phase in runs[0]["timings_ms"].as_object().unwrap().keys() {
        let mut observations = runs
            .iter()
            .map(|r| r["timings_ms"][phase].as_f64().unwrap())
            .collect::<Vec<_>>();
        observations.sort_by(f64::total_cmp);
        medians.insert(phase.clone(), json!(observations[observations.len() / 2]));
    }
    let report = json!({"schema":"hf2q-deepseek4-golden-capture-v1","corpus_id":settings.corpus_id,
        "route":settings.route,"mode":settings.mode,"corpus_sha256":settings.corpus_sha256,
        "native_version":env!("HF2Q_MLX_NATIVE_VERSION"),"resolved_routes":resolved_routes,
        "runs":runs,"medians_ms":medians});
    fs::write(
        settings.output.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires reserved Studio window, canonical official artifact and frozen B1 corpus"]
fn official_artifact_capture_b1_golden() {
    capture().unwrap_or_else(|error| panic!("B1 official artifact capture failed: {error:#}"));
}
