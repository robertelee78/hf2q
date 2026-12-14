//! A graph job, not an HTTP image route. Use V1 output and S1 expansion,
//! and require a real semantic SSE delta before the soft span has committed.
use super::*;
use crate::core::inkling_encoding::{Chat, ImageSize};
use crate::inference::models::inkling2_loop::vision::{Batch, Binding, Image};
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
    let image = ImageSize {
        width: 319,
        height: 319,
    };
    let chat: Chat = serde_json::from_value(
        json!({"reasoning_effort":"none","messages":[{"role":"user","content":[
        {"type":"image"},{"type":"text","text":"Name the dominant color."}]}]}),
    )?;
    let prompt = vocab.tokenizer.render(&chat, &[image])?;
    let span = &prompt.images[0];
    let soft = {
        let bytes = [213u8, 9, 72].repeat(319 * 319);
        let images = [Image {
            bytes: &bytes,
            width: 319,
            height: 319,
            channels: 3,
            grid: [1, 8, 8],
        }];
        let batch = Batch::admit(&images, 128, 2 << 30)?;
        let Binding::Ready(mut tower) = batch.bind(&path, None)? else {
            anyhow::bail!("missing V1 projector")
        };
        let mut rows = tower.forward(&batch)?;
        let output = rows.pop().context("no projected image")?;
        let values = output.as_slice::<f32>()?;
        ensure!(values.len() == span.len() * 2304);
        File::create_new(dir.join("image.f32le"))?.write_all(bytemuck::cast_slice(values))?;
        ProjectedSpan {
            start: span.start,
            rows: values.to_vec(),
            identity: tower.identity().to_owned(),
        }
    };
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let targets = Target::load_lanes(&worker, &path, 256, 2)?;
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
        )
        .unwrap();
        let image = pair.take().map(|(span, ids)| {
            req.prompt = ids;
            span
        });
        let (tx, rx) = mpsc::channel(32);
        submit
            .try_send(Job {
                id: id.to_owned(),
                req,
                session: None,
                tx,
                start,
                image,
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
    run(
        targets,
        None,
        &mut jobs,
        &vocab,
        &AtomicBool::new(false),
        &mut Some(File::create_new(dir.join("image-ids.jsonl"))?),
        &mut Some(File::create_new(&file)?),
    )?;
    let mut semantic = Vec::new();
    for r in receivers {
        semantic = rt.block_on(r)??;
    }
    let first = *semantic.first().context("no semantic SSE progress")?;
    let mut committed = Vec::new();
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
            committed.push(r["job_ns"].as_u64().unwrap() as u128);
        }
    }
    ensure!(
        committed.len() == span.len() && committed[0] < first && first < *committed.last().unwrap(),
        "SSE did not progress inside projected suffix"
    );
    let gaps: Vec<_> = semantic.windows(2).map(|w| w[1] - w[0]).collect();
    eprintln!(
        "{}",
        json!({"image_commits":committed,"semantic_ns":semantic,"gaps_ns":gaps,"qualified":false})
    );
    Ok(())
}
