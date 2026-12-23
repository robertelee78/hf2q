//! A graph job, not an HTTP image route. Use V1 output and S1 expansion,
//! and require a real semantic SSE delta before the soft span has committed.
use super::*;
use crate::core::inkling_encoding::{Chat, ImageSize};
use crate::inference::models::inkling2_loop::vision::{Batch, Image};
use futures::StreamExt;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

#[test]
#[ignore = "exclusive Metal worker, paired C2 projector, authenticated H assets"]
fn image_suffix_and_short_sse() -> Result<()> {
    let _lock = crate::inference::hf2q_gpu_test_lock();
    let dir = PathBuf::from(env::var("HF2Q_INKLING_GRAPH")?);
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let source = PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let vocab = Vocabulary::new(InklingTokenizer::load(&source)?)?;
    // One native image spanning three full tiles and a ragged tail.
    let image = ImageSize {
        width: 879,
        height: 879,
    };
    let chat: Chat = serde_json::from_value(
        json!({"reasoning_effort":"none","messages":[{"role":"user","content":[
        {"type":"image"},{"type":"text","text":"Name the dominant color."}]}]}),
    )?;
    let prompt = vocab.tokenizer.render(&chat, &[image])?;
    let span = &prompt.images[0];
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let (targets, mut tower) = Target::load_serving(&worker, &path, 512, 2, 2, |_| Ok(None))?;
    let soft = {
        let width = image.width as usize;
        let height = image.height as usize;
        let bytes = [213u8, 9, 72].repeat(width * height);
        let images = [Image {
            bytes: &bytes,
            width,
            height,
            channels: 3,
            grid: image.grid(),
        }];
        let batch = Batch::admit(&images, 512, vision::serving_bytes(512))?;
        let mut rows = tower.forward(&batch)?;
        let output = rows.pop().context("no projected image")?;
        let values = output.as_slice::<f32>()?;
        ensure!(values.len() == span.len() * 2304);
        File::create_new(dir.join("image.f32le"))?.write_all(bytemuck::cast_slice(values))?;
        ProjectedSpan {
            start: span.start,
            rows: Arc::from(values),
            digest: Sha256::digest(&bytes).into(),
            identity: tower.identity().to_owned(),
        }
    };
    let (submit, mut jobs) = mpsc::channel(2);
    let rt = Runtime::new()?;
    let metrics = AppState::new(ServerConfig::default()).metrics;
    let start = Instant::now();
    let mut receivers = Vec::new();
    let mut pair = Some((soft, prompt.ids));
    for (id, limit, text) in [
        ("vision", 1, "Name the dominant color."),
        ("short", 40, "Return exactly CEDAR"),
    ] {
        let body = json!({"model":ALIAS,"stream":true,"reasoning_effort":"none","temperature":0,"max_tokens":limit,
            "messages":[{"role":"user","content":text}]});
        let mut req = request::prepare(
            &serde_json::to_vec(&body)?,
            256,
            &Defaults::default(),
            &vocab,
            &Default::default(),
        )
        .unwrap();
        let image = pair.take().map(|(span, ids)| {
            req.prompt = ids;
            span
        });
        let (delivery, rx) = Delivery::new(start, 0, Arc::default());
        submit
            .try_send(Job {
                id: id.to_owned(),
                req,
                session: None,
                delivery,
                image_validation: None,
                projected: image.into_iter().collect(),
            })
            .map_err(|_| anyhow::anyhow!("cannot queue graph job"))?;
        let metrics = metrics.clone();
        let mut out = File::create_new(dir.join(format!("{id}.sse.jsonl")))?;
        receivers.push(rt.spawn(async move {
            let mut stream = generation_events_to_sse_with_metrics(
                rx,
                id.to_owned(),
                ALIAS.to_owned(),
                0,
                SseStreamOptions {
                    include_usage: true,
                    ..Default::default()
                },
                metrics,
            )
            .into_response()
            .into_body()
            .into_data_stream();
            let mut text = String::new();
            let mut semantic = Vec::new();
            let mut done = 0;
            let mut finish = None;
            while let Some(frame) = stream.next().await {
                let frame = frame?;
                let ns = start.elapsed().as_nanos();
                let wire = std::str::from_utf8(&frame)?;
                writeln!(out, "{}", json!({"ns":ns,"wire":wire}))?;
                for line in wire.lines().filter_map(|l| l.strip_prefix("data:")) {
                    if line.trim() == "[DONE]" {
                        done += 1;
                        continue;
                    }
                    let packet: Value = serde_json::from_str(line)?;
                    let choice = &packet["choices"][0];
                    if let Some(content) = choice["delta"]["content"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                    {
                        semantic.push(ns);
                        text.push_str(content);
                    }
                    if let Some(reason) = choice["finish_reason"].as_str() {
                        finish = Some(reason.to_owned());
                    }
                }
            }
            ensure!(
                done == 1
                    && finish.as_deref() == Some(if id == "short" { "stop" } else { "length" }),
                "{id}: terminal {finish:?}, done {done}"
            );
            if id == "short" {
                ensure!(text.trim() == "CEDAR", "short text {text:?}");
            }
            Ok::<_, anyhow::Error>(semantic)
        }));
    }
    drop(submit);
    let file = dir.join("image-schedule.jsonl");
    // Admit the short stream *inside* the projected suffix. If both
    // arrive together, tiled text can finish before the first soft row.
    let mut owners = targets
        .into_iter()
        .map(|t| {
            let recovery = Recovery::new(&t)?;
            Ok((t, recovery))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut trace = Some(File::create_new(dir.join("image-ids.jsonl"))?);
    let mut log = Some(File::create_new(&file)?);
    let stopping = AtomicBool::new(false);
    let mut owner = Owner::new(
        &mut owners,
        jobs.max_capacity(),
        &vocab,
        &stopping,
        &mut trace,
        &mut log,
    )?;
    owner.admit(jobs.try_recv()?)?;
    loop {
        let (active, turn) = owner
            .lanes
            .iter_mut()
            .find_map(|lane| lane.active.as_mut())
            .context("image job finished early")?;
        if turn.target().position() > span.start {
            break;
        }
        let handle = active.handle;
        owner.round += 1;
        owner.service(handle, true, STAGES, Instant::now() + QUANTUM)?;
    }
    drive(owner, Some(tower), &mut jobs)?;
    let mut semantic = Vec::new();
    for r in receivers {
        semantic = rt.block_on(r)??;
    }
    let first = *semantic.first().context("no semantic SSE progress")?;
    let mut committed = Vec::new();
    let mut next_patch = span.start;
    let mut round = 0;
    let mut spent = 0;
    for line in BufReader::new(File::open(file)?).lines() {
        let r: Value = serde_json::from_str(&line?)?;
        let turn = r["round"].as_u64().unwrap();
        if turn != round {
            round = turn;
            spent = 0;
        }
        spent += r["stages"].as_u64().unwrap() as usize;
        ensure!(spent <= STAGES, "aggregate stage overrun");
        if r["image"] == true && r["after"] != r["before"] {
            let before = r["before"].as_u64().unwrap() as usize;
            let after = r["after"].as_u64().unwrap() as usize;
            ensure!(
                before == next_patch
                    && after > before
                    && after <= span.end
                    && after - before <= Target::PREFILL_ROWS,
                "noncontiguous projected tile"
            );
            next_patch = after;
            committed.push(r["job_ns"].as_u64().unwrap() as u128);
        }
    }
    ensure!(
        next_patch == span.end && committed[0] < first && first < *committed.last().unwrap(),
        "SSE did not progress inside projected suffix"
    );
    let gaps: Vec<_> = semantic.windows(2).map(|w| w[1] - w[0]).collect();
    eprintln!(
        "{}",
        json!({"image_commits":committed,"semantic_ns":semantic,"gaps_ns":gaps,"qualified":false})
    );
    Ok(())
}

// Drive the same request preparation, sampler, job and scheduler as serve.
// Synchronize just the test admissions so host jitter cannot move a decoder
// off the first shared stage. Live Mixed service never waits for alignment.
#[test]
#[ignore = "exclusive Metal worker, paired C2 and authenticated H tokenizer"]
fn converted_cohort() -> Result<()> {
    let _lock = crate::inference::hf2q_gpu_test_lock();
    let dir = PathBuf::from(env::var("HF2Q_INKLING_GRAPH")?);
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let source = PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let vocab = Vocabulary::new(InklingTokenizer::load(&source)?)?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut owners = Target::load_lanes(&worker, &path, 128, 4)?
        .into_iter()
        .map(|t| {
            let r = Recovery::new(&t)?;
            Ok((t, r))
        })
        .collect::<Result<Vec<_>>>()?;
    let file = dir.join("cohort-ids.jsonl");
    let log = dir.join("cohort-schedule.jsonl");
    let mut trace = Some(File::create_new(&file)?);
    let mut schedule = Some(File::create_new(&log)?);
    let stopping = AtomicBool::new(false);
    let mut owner = Owner::new(&mut owners, 4, &vocab, &stopping, &mut trace, &mut schedule)?;
    let mut next = 0;
    let prompts = [
        "Return exactly CEDAR",
        "What is 5 + 8?",
        "Count backwards from twenty.",
        "Name one animal found in the sea.",
    ];
    // Control each job alone. Cancel one receiver inside the second shared
    // input, then reuse the released lane with a fresh generation.
    for (name, indices) in [
        ("solo", &[0][..]),
        ("solo", &[1]),
        ("solo", &[2]),
        ("solo", &[3]),
        ("group", &[2, 0, 3, 1]),
        ("reuse", &[2]),
        ("stagger", &[0, 1, 2, 3]),
    ] {
        let mut consumers = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(120);
        for &i in indices {
            let body = json!({"model":ALIAS,"stream":true,"reasoning_effort":"none","temperature":0,"max_tokens":6+i,
                "messages":[{"role":"user","content":prompts[i]}]});
            let req = request::prepare(
                &serde_json::to_vec(&body)?,
                128,
                &Defaults::default(),
                &vocab,
                &Default::default(),
            )
            .unwrap();
            let (delivery, rx) = Delivery::new(Instant::now(), 0, Arc::default());
            consumers.push(rx);
            let id = format!("{name}-{i}");
            owner.admit(Job {
                id: id.clone(),
                req,
                session: None,
                delivery,
                image_validation: None,
                projected: Vec::new(),
            })?;
            let (slot, handle) = owner
                .lanes
                .iter()
                .enumerate()
                .find_map(|(j, l)| {
                    let (a, _) = l.active.as_ref()?;
                    (a.job.id == id).then_some((j, a.handle))
                })
                .unwrap();
            while owner.lanes[slot]
                .active
                .as_ref()
                .unwrap()
                .0
                .decode
                .is_none()
            {
                owner.round += 1;
                ensure!(
                    owner.service(handle, true, STAGES, deadline)? > 0,
                    "cohort prefill timeout"
                );
            }
        }
        let mut served = 0;
        while owner.lanes.iter().any(|l| l.active.is_some()) {
            let SchedulerStep::Decode { mut handles } = owner
                .scheduler
                .step()
                .map_err(|e| anyhow::anyhow!("schedule failed {e:?}"))?
            else {
                anyhow::bail!("missing ready decoders");
            };
            // Force a one-credit split after the first head, then disconnect
            // before its FFN. Count service, not scheduler iterations.
            let budget = if name == "stagger" && served == 0 {
                // Two non-adjacent clients arrive a visit ahead. Give both
                // pairs a tight round before any spare credits are available.
                handles.retain(|h| h.slot_id.0 % 2 == 0);
                assert_eq!(handles.len(), 2);
                4
            } else if name == "stagger" && served == 4 {
                8
            } else if name == "group" && served == 97 * 4 {
                4
            } else {
                STAGES
            };
            if name == "group" && served == 98 * 4 {
                consumers[0].close();
            }
            owner.round += 1;
            let used = owner.decode(&mut handles, &mut next, budget, deadline)?;
            ensure!(
                (1..=budget).contains(&used),
                "decoder timed out or overspent"
            );
            served += used;
        }
    }
    drop(owner);
    let records = |path| {
        BufReader::new(File::open(path)?)
            .lines()
            .map(|l| Ok(serde_json::from_str::<Value>(&l?)?))
            .collect::<Result<Vec<_>>>()
    };
    let ids = records(file)?;
    let pair = |key: String| {
        ids.iter()
            .filter(|r| r["id"] == key)
            .map(|r| json!([r["stage"], r["ids"], r["terminal"], r["headers"]]))
            .collect::<Vec<_>>()
    };
    for i in 0..4 {
        let expected = pair(format!("solo-{i}"));
        assert_eq!(expected.len(), 2);
        let actual = if i == 2 { "reuse" } else { "group" };
        assert_eq!(pair(format!("{actual}-{i}")), expected);
        assert_eq!(pair(format!("stagger-{i}")), expected);
    }
    assert_eq!(pair("group-2".into()).len(), 1);
    let mut rows = records(log)?;
    let stagger = |r: &Value| r["id"].as_str().unwrap().starts_with("stagger-");
    let first_head = rows
        .iter()
        .filter(|r| stagger(r) && r["phase"] == "decode")
        .find(|r| r["after"] != r["before"])
        .context("no staggered token committed")?;
    assert_eq!(first_head["joint"][0]["head_rows"], 4);
    rows.retain(|r| !stagger(r));
    let count = |name: &str, n: usize| {
        rows.iter()
            .filter(|r| {
                r["joint"][0]["rows"] == n && r["joint"][0][name].as_u64().is_some_and(|x| x > 0)
            })
            .count()
    };
    assert_eq!(count("attention", 4), 49 * 4);
    assert_eq!(count("experts", 4), 48 * 4);
    assert_eq!(count("head_rows", 4), 4);
    assert!(count("head_rows", 3) > 0);
    let aborted = rows
        .iter()
        .find(|r| r["cancelled"] == true)
        .context("no cancelled row")?;
    assert_eq!(aborted["id"], "group-2");
    assert_eq!(aborted["before"], aborted["after"]);
    eprintln!(
        "{}",
        json!({"consumer":"cohort","headers_and_ids_equal":true,"joint4_heads":count("head_rows",4),"joint3_heads":count("head_rows",3),"cancelled":aborted})
    );
    Ok(())
}

#[test]
fn expired_sample_cannot_record_a_successful_terminal() -> Result<()> {
    let mut trace = Some(tempfile::tempfile()?);
    let (mut delivery, mut rx) =
        Delivery::new(Instant::now() - Duration::from_secs(2), 1, Arc::default());
    let record = TokenRecord {
        id: "expired",
        stage: "stop",
        ids: &[123],
        cached: 0,
        terminal: Some(200006),
        headers: &[],
        recovery: None,
    };
    let done = GenerationEvent::Done {
        finish_reason: "stop",
        prompt_tokens: 1,
        completion_tokens: 1,
        stats: StreamStats::default(),
    };
    let outcome = delivery.finish_sample(record, &mut trace, done)?;
    assert!(matches!(outcome, Sample::Cancelled));
    assert_eq!(trace.unwrap().metadata()?.len(), 0);
    delivery.cancel();
    drop(delivery);
    assert!(
        matches!(rx.try_recv()?,GenerationEvent::Error(reason) if reason.contains("timed out"))
    );
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
    Ok(())
}

/// Compare the actual sampler inputs, not just the final text. Each head is
/// evaluated once, then replayed inline with an independent request and RNG.
#[test]
#[ignore = "exclusive Metal worker, converted C2 target, authenticated H assets"]
fn sampled_mask_overlaps_metal() -> Result<()> {
    use mlx_native::command_timeline as clock;
    let _lock = crate::inference::hf2q_gpu_test_lock();
    let dir = PathBuf::from(env::var("HF2Q_INKLING_GRAPH")?);
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let source = PathBuf::from(env::var("HF2Q_INKLING_SOURCE")?);
    let vocab = Vocabulary::new(InklingTokenizer::load(&source)?)?;
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut target = Target::load_lanes(&worker, &path, 128, 1)?.pop().unwrap();
    let body = serde_json::to_vec(
        &json!({"model":ALIAS,"messages":[{"role":"user","content":"Return a six digit code."}],
        "grammar":"root ::= [0-9] [0-9] [0-9] [0-9] [0-9] [0-9]\n", "reasoning_effort":"none",
        "max_tokens":32,"seed":643,"temperature":0.83,"top_p":0.93,"top_k":37,"min_p":0.01,
        "frequency_penalty":0.2,"presence_penalty":0.1,"repetition_penalty":1.05}),
    )?;
    let prepare = || {
        request::prepare(
            &body,
            128,
            &Defaults::default(),
            &vocab,
            &Default::default(),
        )
        .unwrap()
    };
    let (mut req, mut reference) = (prepare(), prepare());
    let mut decoder = decode::Decode::new(&req, &vocab);
    let mut inline = decode::Decode::new(&reference, &vocab);
    let mut masks = decode::MaskWorker::default();
    let mut file = File::create_new(dir.join("mask-commands.jsonl"))?;
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut output = String::new();
    let mut consumed = 0;
    let mut overlap = 0.;
    let mut cpu = 0.;
    // Keep collection scoped even if a comparison panics.
    struct Timeline;
    impl Drop for Timeline {
        fn drop(&mut self) {
            clock::set_enabled(false);
            drop(clock::drain());
            drop(clock::drain_marks());
        }
    }
    let _timeline = Timeline;
    clock::set_enabled(true);
    target.begin_prefill(&req.prompt, true)?;
    loop {
        let mut row = loop {
            ensure!(Instant::now() < deadline, "head timeout");
            if let Poll::Ready(row) = target.resume_row(STAGES, deadline)?.result {
                break row.context("missing head")?;
            }
        };
        decoder.wait_mask()?;
        let mut scores = row.logits.clone();
        let actual = decoder.step(&mut req, &mut row.logits, |event| {
            if let GenerationEvent::Delta {
                kind: DeltaKind::Content,
                text,
            } = event
            {
                output.push_str(&text);
            }
            Ok(())
        })?;
        let expected = inline.step(&mut reference, &mut scores, |_| Ok(()))?;
        ensure!(
            scores
                .iter()
                .zip(&row.logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "masked logits differ at {:?}",
            decoder.generated
        );
        assert_eq!(actual, expected);
        let mask = decoder.take_mask_interval();
        let mut gpu = Vec::new();
        for c in clock::drain() {
            ensure!(
                c.completed
                    && !c.waited_in_drain
                    && c.gpu_end_s > c.gpu_start_s
                    && c.gpu_start_s > 0.
            );
            gpu.push([c.gpu_start_s, c.gpu_end_s]);
        }
        drop(clock::drain_marks());
        if let Some([a, b, t]) = mask {
            ensure!(a < b && b <= t);
            consumed += 1;
            cpu += b - a;
            overlap += gpu
                .iter()
                .map(|[s, e]| (e.min(b) - s.max(a)).max(0.))
                .sum::<f64>();
        }
        writeln!(
            file,
            "{}",
            json!({"token":actual.0,"finish":actual.1,"mask_start_end_applied_s":mask,"gpu_s":gpu,
            "masked_logits_sha256":hex::encode(Sha256::digest(bytemuck::cast_slice(&scores)))})
        )?;
        if let Some(reason) = actual.1 {
            assert_eq!(reason, "stop");
            break;
        }
        decoder.prepare_mask(&req, &mut masks, true)?;
        target.begin_row(actual.0, true)?;
    }
    assert_eq!(clock::dropped(), 0);
    assert_eq!(clock::dropped_marks(), 0);
    assert_eq!(output.len(), 6);
    assert!(output.bytes().all(|b| b.is_ascii_digit()));
    assert!(consumed >= 3 && overlap > 0.);
    eprintln!(
        "{}",
        json!({"consumer":"sampled-mask","ids":decoder.generated,"answer":output,"consumed":consumed,"mask_ms":cpu*1000.,"metal_overlap_ms":overlap*1000.})
    );
    Ok(())
}
