use std::time::Instant;

use anyhow::{ensure, Result};
use mlx_native::MlxBuffer;
use serde_json::Value;

use super::super::model::Deepseek4Model;
use super::record::{event, Lane};

pub(super) fn plan(tokens: usize, cap: usize) -> Vec<usize> {
    let mut remaining = tokens;
    let mut chunks = Vec::new();
    while remaining > 0 {
        let mut rows = remaining.min(cap);
        if remaining > rows && remaining - rows < 33 {
            rows -= 33 - (remaining - rows);
        }
        chunks.push(rows);
        remaining -= rows;
    }
    chunks
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn head(model: &mut Deepseek4Model, state: &MlxBuffer) -> Result<MlxBuffer> {
    let last = model.last_token_state(state)?;
    model.forward_logits(&last)
}

pub(super) fn prefill(
    model: &mut Deepseek4Model,
    lane: &mut Lane,
    id: usize,
    tokens: &[u32],
    chunks: &[usize],
    wrapper: bool,
    schedule: &mut Vec<Value>,
    kind: &str,
) -> Result<f64> {
    let mut total = 0.0;
    for &rows in chunks {
        let start = lane.cache.position();
        event(schedule, kind, &[id], &[start], &[rows]);
        if wrapper {
            let entry = schedule.last_mut().unwrap();
            entry["wrapper_dispatch_plan"] =
                serde_json::json!(wrapper_dispatch_plan(model, start, rows)?);
            entry["plan_evidence"] = serde_json::json!("source-derived-production-wrapper");
        }
        let clock = Instant::now();
        let state = if wrapper {
            model.forward_verifier_prompt(&tokens[start..start + rows], &mut lane.cache)?
        } else {
            model.forward_verifier_prefill(&tokens[start..start + rows], &mut lane.cache)?
        };
        if lane.cache.position() == tokens.len() {
            lane.logits = Some(head(model, &state)?);
        }
        total += elapsed(clock);
        ensure!(
            lane.cache.position() == start + rows,
            "prefill publication mismatch"
        );
    }
    lane.freeze_prompt(tokens)?;
    Ok(total)
}

pub(super) fn decode(
    model: &mut Deepseek4Model,
    lane: &mut Lane,
    id: usize,
    count: usize,
    lead: bool,
    schedule: &mut Vec<Value>,
) -> Result<f64> {
    let mut total = 0.0;
    for _ in 0..count {
        ensure!(
            lane.logits
                .as_ref()
                .unwrap()
                .as_logical_slice::<f32>()?
                .iter()
                .all(|x| x.is_finite()),
            "nonfinite decode logits"
        );
        let token = model.greedy_token(lane.logits.as_ref().unwrap())?;
        event(
            schedule,
            if lead { "lead_in" } else { "decode" },
            &[id],
            &[lane.cache.position()],
            &[1],
        );
        let clock = Instant::now();
        let state = model.forward_verifier_one(token, &mut lane.cache)?;
        lane.logits = Some(model.forward_logits(&state)?);
        total += elapsed(clock);
        lane.remember_logits()?;
        if lead {
            lane.lead.push(token);
        } else {
            lane.generated.push(token);
        }
    }
    Ok(total)
}

pub(super) fn cooperative(
    model: &mut Deepseek4Model,
    lanes: &mut [Lane],
    ids: &[usize],
    tokens: &[u32],
    rows: usize,
    schedule: &mut Vec<Value>,
) -> Result<f64> {
    let positions = lanes
        .iter()
        .map(|lane| lane.cache.position())
        .collect::<Vec<_>>();
    let batches = positions
        .iter()
        .map(|&p| &tokens[p..p + rows])
        .collect::<Vec<_>>();
    event(
        schedule,
        "cooperative_prefill",
        ids,
        &positions,
        &vec![rows; lanes.len()],
    );
    let mut caches = lanes
        .iter_mut()
        .map(|lane| &mut lane.cache)
        .collect::<Vec<_>>();
    let clock = Instant::now();
    let states =
        model.forward_verifier_prefill_cohort_with_commit_gate(&batches, &mut caches, || Ok(()))?;
    for (lane, state) in lanes.iter_mut().zip(&states) {
        if lane.cache.position() == tokens.len() {
            lane.logits = Some(head(model, state)?);
        }
    }
    let duration = elapsed(clock);
    for (lane, &position) in lanes.iter().zip(&positions) {
        ensure!(
            lane.cache.position() == position + rows,
            "cohort publication mismatch"
        );
    }
    Ok(duration)
}

/// Returns the full batched head without reading its rows. Mixed execution
/// retains this buffer across the subsequent cooperative transaction.
pub(super) fn joint(
    model: &mut Deepseek4Model,
    lanes: &mut [Lane],
    ids: &[usize],
    schedule: &mut Vec<Value>,
) -> Result<(MlxBuffer, f64)> {
    for lane in lanes.iter() {
        ensure!(
            lane.logits
                .as_ref()
                .unwrap()
                .as_logical_slice::<f32>()?
                .iter()
                .all(|x| x.is_finite()),
            "nonfinite joint input logits"
        );
    }
    let tokens = lanes
        .iter()
        .map(|lane| model.greedy_token(lane.logits.as_ref().unwrap()))
        .collect::<Result<Vec<_>>>()?;
    let positions = lanes
        .iter()
        .map(|lane| lane.cache.position())
        .collect::<Vec<_>>();
    event(
        schedule,
        "joint_decode",
        ids,
        &positions,
        &vec![1; lanes.len()],
    );
    let mut caches = lanes
        .iter_mut()
        .map(|lane| &mut lane.cache)
        .collect::<Vec<_>>();
    let clock = Instant::now();
    let state =
        model.forward_verifier_decode_joint_with_commit_gate(&tokens, &mut caches, || Ok(()))?;
    let logits = model.forward_logits(&state)?;
    let duration = elapsed(clock);
    for ((lane, token), position) in lanes.iter_mut().zip(tokens).zip(positions) {
        ensure!(
            lane.cache.position() == position + 1,
            "joint publication mismatch"
        );
        lane.generated.push(token);
    }
    Ok((logits, duration))
}

pub(super) fn consume_joint(
    model: &Deepseek4Model,
    lanes: &mut [Lane],
    logits: MlxBuffer,
) -> Result<()> {
    let vocab = model.cfg.vocab_size as usize;
    ensure!(
        logits.shape() == [lanes.len(), vocab],
        "joint head extent mismatch"
    );
    // Read only at this boundary: for mixed, the subsequent prefill is complete.
    ensure!(
        logits
            .as_logical_slice::<f32>()?
            .iter()
            .all(|x| x.is_finite()),
        "nonfinite joint logits"
    );
    for (row, lane) in lanes.iter_mut().enumerate() {
        lane.logits = Some(
            logits
                .slice_view((row * vocab * 4) as u64, vocab)
                .with_shape(vec![1, vocab])?,
        );
        lane.remember_logits()?;
    }
    Ok(())
}

pub(super) struct Execution {
    pub lanes: Vec<Lane>,
    pub schedule: Vec<Value>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub mixed_decode_ms: f64,
    pub mixed_prefill_ms: f64,
}

pub(super) fn execute(
    model: &mut Deepseek4Model,
    tokens: &[u32],
    route: &str,
) -> Result<Execution> {
    let width = match route {
        "cooperative2" => 2,
        "cooperative4" | "joint4" | "mixed" => 4,
        _ => 1,
    };
    let mut run = Execution {
        lanes: (0..width)
            .map(|_| Lane::cold(model))
            .collect::<Result<_>>()?,
        schedule: Vec::new(),
        prefill_ms: 0.0,
        decode_ms: 0.0,
        mixed_decode_ms: 0.0,
        mixed_prefill_ms: 0.0,
    };
    if width > 1 {
        for lane in &mut run.lanes {
            lane.evaluated_logits = Some(Vec::new());
        }
    }
    match route {
        "cooperative2" | "cooperative4" => {
            let ids = (0..width).collect::<Vec<_>>();
            for rows in plan(tokens.len(), 2048 / width) {
                run.prefill_ms +=
                    cooperative(model, &mut run.lanes, &ids, tokens, rows, &mut run.schedule)?;
            }
            for lane in &mut run.lanes {
                lane.freeze_prompt(tokens)?;
            }
        }
        "joint4" | "mixed" => {
            let ready = if route == "mixed" { 2 } else { 4 };
            for id in 0..ready {
                let setup = prefill(
                    model,
                    &mut run.lanes[id],
                    id,
                    tokens,
                    &plan(tokens.len(), 2048),
                    false,
                    &mut run.schedule,
                    "prefill",
                )?;
                decode(model, &mut run.lanes[id], id, id, true, &mut run.schedule)?;
                if route == "joint4" {
                    run.prefill_ms += setup;
                }
            }
        }
        _ => {
            let wrapper = route == "serial";
            let chunks = if wrapper || route == "one_shot" {
                vec![tokens.len()]
            } else {
                plan(tokens.len(), 2048)
            };
            run.prefill_ms += prefill(
                model,
                &mut run.lanes[0],
                0,
                tokens,
                &chunks,
                wrapper,
                &mut run.schedule,
                if wrapper { "prompt" } else { "prefill" },
            )?;
        }
    }
    if route == "joint4" {
        for _ in 0..8 {
            let (logits, ms) = joint(model, &mut run.lanes, &[0, 1, 2, 3], &mut run.schedule)?;
            run.decode_ms += ms;
            consume_joint(model, &mut run.lanes, logits)?;
        }
    } else if route == "mixed" {
        for rows in plan(tokens.len(), 256) {
            let (decoders, prefills) = run.lanes.split_at_mut(2);
            let (held, ms) = joint(model, decoders, &[0, 1], &mut run.schedule)?;
            run.mixed_decode_ms += ms;
            run.mixed_prefill_ms +=
                cooperative(model, prefills, &[2, 3], tokens, rows, &mut run.schedule)?;
            consume_joint(model, decoders, held)?;
        }
        for lane in &mut run.lanes[2..] {
            lane.freeze_prompt(tokens)?;
        }
        run.prefill_ms = run.mixed_prefill_ms;
        run.decode_ms = run.mixed_decode_ms;
        for id in 2..4 {
            run.decode_ms += decode(model, &mut run.lanes[id], id, 8, false, &mut run.schedule)?;
        }
    } else {
        for (id, lane) in run.lanes.iter_mut().enumerate() {
            run.decode_ms += decode(model, lane, id, 8, false, &mut run.schedule)?;
        }
    }
    Ok(run)
}

/// Audit the existing wrapper's resolved chunk plan, without claiming an
/// instrumented observation of its internal calls.
pub(super) fn wrapper_dispatch_plan(
    model: &Deepseek4Model,
    mut position: usize,
    mut remaining: usize,
) -> Result<Vec<Value>> {
    let windows = model.matrix_prefill_window_multiplier()?;
    let mut entries = Vec::new();
    while remaining > 0 {
        let rows = super::super::verifier_forward::matrix_prefill_chunk_len(
            position,
            remaining,
            model.cfg.sliding_window as usize,
            windows,
        );
        if rows == 0 {
            break;
        }
        entries.push(serde_json::json!({"kind":"prefill","position":position,"rows":rows}));
        position += rows;
        remaining -= rows;
    }
    while remaining > 0 {
        let rows = model.token_wise_step_rows().min(remaining);
        entries.push(
            serde_json::json!({"kind":if rows == 1 { "decode" } else { "rows_step" },
            "position":position,"rows":rows}),
        );
        position += rows;
        remaining -= rows;
    }
    Ok(entries)
}
