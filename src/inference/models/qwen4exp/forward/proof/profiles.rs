//! C3 target-head evidence. Generate the panel with E1 before access to a
//! candidate. Reproduce it from the exact loaded tokenizer/processor, with a
//! fresh G1 cache per prompt and greedy continuation only AFTER the last row.
use super::*;
use crate::convert::arch::qwen4exp::{Profile, VerifiedSet};
use crate::core::qwen4_encoding::{Chat, Effort, Json, Qwen4Tokenizer, EOS, VOCAB};
use crate::inference::vision::qwen4::{prepare_image, Arithmetic, Prepared, Tower, VideoPlan};
use crate::models::vit::qwen4::{Pair, Profile as Vision};
use image::{ImageFormat, Rgb, RgbImage};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{Cursor, Write};
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    chat: Chat,
    // V1 processor inputs. Video starts at decoded RGB, not a V0 container proof.
    media: Option<[usize; 2]>,
    generate: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Requests {
    panel: String,
    window: usize,
    cases: Vec<Case>,
}

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn media(panel: &str, pair: [usize; 2]) -> Result<(Prepared, Vec<String>, String)> {
    let colors = [
        Rgb([255u8, 0, 0]),
        Rgb([0, 255, 0]),
        Rgb([0, 0, 255]),
        Rgb([255, 255, 0]),
    ];
    ensure!(
        pair[0] < 4 && pair[1] < 4 && pair[0] != pair[1],
        "invalid media pair"
    );
    if panel == "image" {
        let img = RgbImage::from_fn(256, 256, |x, _| colors[pair[usize::from(x >= 128)]]);
        let mut png = Cursor::new(Vec::new());
        img.write_to(&mut png, ImageFormat::Png)?;
        Ok((prepare_image(png.get_ref())?, vec![], sha(png.get_ref())))
    } else {
        ensure!(panel == "video", "unexpected media");
        let plan = VideoPlan::new(256, 256, 120, 30, 1, 30.)?;
        let frames = plan.indices().iter().map(|&i| {
            Ok((
                i,
                RgbImage::from_pixel(256, 256, colors[pair[usize::from(i >= 60)]]),
            ))
        });
        let data = plan.prepare(frames)?;
        let digest = sha(&serde_json::to_vec(&(120, 30, 1, data.frames()))?);
        Ok((data, plan.timestamps().to_vec(), digest))
    }
}

struct Prompt {
    tokens: Vec<Token>,
    prepared: Option<Prepared>,
    record: Value,
}

// E1 keeps ordinary BPE runs separate across content parts. Keep the
// question last, with whole numbered lines and then single-space runs.
fn pad(
    tok: &Qwen4Tokenizer,
    chat: &mut Chat,
    mut spare: usize,
    depth: Option<usize>,
) -> Result<()> {
    let [Json::Object(message)] = chat.messages.as_mut_slice() else {
        anyhow::bail!("expected one user message")
    };
    let Some(Json::Array(parts)) = message.get_mut("content") else {
        anyhow::bail!("expected ordered content")
    };
    let question = parts.pop().context("missing question")?;
    let mut filler = Vec::new();
    loop {
        let line = format!("row {}: basalt\n", filler.len());
        let n = tok.ordinary(&line)?.len();
        if n > spare {
            break;
        }
        spare -= n;
        filler.push(Json::String(line));
    }
    if let Some(depth) = depth {
        let key = parts.pop().context("missing amber key")?;
        filler.insert(depth * filler.len() / 100, key);
    }
    parts.extend(filler);
    parts.extend((0..spare).map(|_| Json::String(" ".into())));
    parts.push(question);
    Ok(())
}

fn prompt(
    tok: &Qwen4Tokenizer,
    case: &mut Case,
    panel: &str,
    index: usize,
    window: usize,
) -> Result<Prompt> {
    let mut raw = tok.render(&case.chat)?;
    let media = case.media.map(|pair| media(panel, pair)).transpose()?;
    let mut stamps = Vec::new();
    let mut expanded = raw.len();
    if let Some((data, times, _)) = &media {
        let g = data.grid();
        // The processor replaces only the pad. E1's outer controls stay
        // around both kinds; each video timestamp introduces an inner pair.
        expanded = expanded.checked_sub(1).context("missing media pad")?
            + g.temporal * (g.height / 2 * (g.width / 2));
        for time in times {
            let stamp = tok.ordinary(time)?;
            expanded += stamp.len() + 2;
            stamps.push(stamp);
        }
    }
    let full = case.generate == 512;
    if full {
        let depth = if panel == "retrieval" {
            Some(*[5, 50, 95].get(index).context("wrong retrieval index")?)
        } else {
            None
        };
        let spare = 1536usize
            .checked_sub(expanded)
            .context("prompt exceeds 2K cell")?;
        pad(tok, &mut case.chat, spare, depth)?;
        raw = tok.render(&case.chat)?;
    }
    ensure!(
        case.chat.add_generation_prompt && case.chat.effort()? == Effort::Off,
        "expected E1 generation prompt, reasoning off"
    );
    let mut ids = Vec::new();
    let mut rope = Vec::new();
    let mut position = 0;
    let text = |seq: &[u32], ids: &mut Vec<u32>, rope: &mut Vec<[u32; 3]>, p: &mut u32| {
        for &id in seq {
            ids.push(id);
            rope.push([*p; 3]);
            *p += 1;
        }
    };
    let mut binding = Value::Null;
    let mut prepared = None;
    let markers: Vec<_> = raw
        .iter()
        .enumerate()
        .filter(|(_, id)| matches!(**id, IMAGE_ID | VIDEO_ID))
        .collect();
    if let Some((data, times, content)) = media {
        ensure!(markers.len() == 1, "expected one E1 media item");
        let (i, &marker) = markers[0];
        ensure!(
            i > 0
                && raw.get(i - 1) == Some(&248053)
                && raw.get(i + 1) == Some(&248054)
                && marker == if panel == "image" { IMAGE_ID } else { VIDEO_ID },
            "wrong placeholder"
        );
        let g = data.grid();
        let (h, w) = (g.height / 2, g.width / 2);
        ensure!(
            (marker == IMAGE_ID && g.temporal == 1 && stamps.is_empty())
                || (marker == VIDEO_ID && stamps.len() == g.temporal),
            "wrong media segment count"
        );
        text(&raw[..i], &mut ids, &mut rope, &mut position);
        for t in 0..g.temporal {
            if marker == VIDEO_ID {
                text(&stamps[t], &mut ids, &mut rope, &mut position);
                text(&raw[i - 1..i], &mut ids, &mut rope, &mut position);
            }
            for y in 0..h {
                for x in 0..w {
                    ids.push(marker);
                    rope.push([position, position + y as u32, position + x as u32]);
                }
            }
            position += h.max(w) as u32;
            if marker == VIDEO_ID {
                text(&raw[i + 1..i + 2], &mut ids, &mut rope, &mut position);
            }
        }
        text(&raw[i + 1..], &mut ids, &mut rope, &mut position);
        binding = json!({"grid":[g.temporal,g.height,g.width],"timestamps":times,"frames":data.frames(),
                         "content":content,"patches":sha(bytemuck::cast_slice(data.patches()))});
        prepared = Some(data);
    } else {
        ensure!(markers.is_empty(), "missing media");
        text(&raw, &mut ids, &mut rope, &mut position);
    }
    ensure!(
        !ids.is_empty() && ids.len() <= 8192 && case.generate <= 4096,
        "invalid C3 cell size"
    );
    ensure!(!full || ids.len() == 1536, "incorrect 2K panel span");
    let tokens = ids
        .iter()
        .zip(&rope)
        .enumerate()
        .map(|(i, (&id, &rope))| Token {
            id,
            rope,
            absolute: i as u32,
            segment: 0,
            valid: true,
        })
        .collect();
    let record = json!({"ids":ids,"positions":rope,"media":binding,"generate":case.generate,
                        "padded_messages":full.then_some(&case.chat.messages),
                        "windows":ids.chunks(window).map(<[u32]>::len).collect::<Vec<_>>()});
    Ok(Prompt {
        tokens,
        prepared,
        record,
    })
}

fn inputs(
    root: &Path,
    tok: &Qwen4Tokenizer,
    prepare: bool,
) -> Result<(Requests, Vec<Prompt>, String)> {
    let bytes = fs::read(root.join("requests.json"))?;
    let mut requests: Requests = serde_json::from_slice(&bytes)?;
    ensure!(
        (1..=128).contains(&requests.window) && (1..=64).contains(&requests.cases.len()),
        "bad C3 plan"
    );
    let mut prompts = Vec::new();
    for (i, case) in requests.cases.iter_mut().enumerate() {
        let p = prompt(tok, case, &requests.panel, i, requests.window)?;
        if let (true, Some(data)) = (prepare, &p.prepared) {
            fs::File::create_new(root.join(format!("{i}.patches")))?
                .write_all(bytemuck::cast_slice(data.patches()))?;
        }
        prompts.push(p);
    }
    let plan = serde_json::to_vec(
        &json!({"schema":"hf2q.qwen4.c3.panel.v1","requests":sha(&bytes),
        "panel":requests.panel,"mask":"causal-valid-segment0","cache":"cold-then-contiguous",
        "head":"target","cases":prompts.iter().map(|p| &p.record).collect::<Vec<_>>()}),
    )?;
    let path = root.join("panel.json");
    if prepare {
        fs::File::create_new(path)?.write_all(&plan)?;
    } else {
        ensure!(fs::read(path)? == plan, "C3 loaded input or schedule drift");
    }
    Ok((requests, prompts, sha(&plan)))
}

#[test]
#[ignore = "C3: original tokenizer; CPU only, no candidate"]
fn c3_inputs() -> Result<()> {
    let tok = Qwen4Tokenizer::load(&env_path("HF2Q_C3_HF")?)?;
    inputs(&env_path("HF2Q_C3_ROOT")?, &tok, true)?;
    Ok(())
}

fn next(logits: &[f32]) -> Result<u32> {
    let row = logits
        .rchunks_exact(VOCAB as usize)
        .next()
        .context("missing logit row")?;
    Ok(row
        .iter()
        .enumerate()
        .reduce(|a, b| if b.1 > a.1 { b } else { a })
        .unwrap()
        .0 as u32)
}

#[test]
#[ignore = "C3: verified paired descriptor, predeclared panel, reserved Metal device"]
fn c3_capture() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let root = env_path("HF2Q_C3_ROOT")?;
    let out = env_path("HF2Q_C3_OUT")?;
    fs::create_dir(&out)?;
    let set = Arc::new(VerifiedSet::open(&env_path("HF2Q_C3_MODEL")?)?);
    let expected = match set.profile {
        Profile::B1 => Vision::Official,
        Profile::Q8 => Vision::Q8,
        Profile::Q4 => Vision::Q4,
        Profile::B2 => anyhow::bail!("C3 requires B1 geometry"),
    };
    let tok = Qwen4Tokenizer::from_gguf(set.text())?;
    let (requests, prompts, panel) = inputs(&root, &tok, false)?;
    let seal = std::env::var("HF2Q_C3_SEAL")?;
    ensure!(
        sha(&fs::read(root.join("seal.json"))?) == seal,
        "wrong external C3 seal"
    );
    let pair = Pair::from_verified(Arc::clone(&set), expected)?;
    let projector = set.projector_digest()?.context("missing C3 projector")?;
    let source = Source::from_verified(set)?;
    let device = MlxDevice::new()?;
    let cancel = AtomicBool::new(false);
    let mut table = reader(&source, &device, Precision::Bf16, requests.window, &cancel)?;
    let mut graph = source.load(&device, 72 << 30)?;
    let mut tower = if prompts.iter().any(|p| p.prepared.is_some()) {
        Some(Tower::load(&pair, Arithmetic::Bf16)?)
    } else {
        None
    };
    let mut raw = fs::File::create_new(out.join("logits.bf16"))?;
    let mut packed = Vec::with_capacity(VOCAB as usize);
    let mut digest = Sha256::new();
    let mut results = Vec::new();
    let d = source.descriptor();
    for (p, case) in prompts.iter().zip(&requests.cases) {
        let mut id = cache::tests::identity();
        id.model_set = d.model_set;
        id.tokenizer = d.token_map;
        id.profile = Sha256::digest(&d.profile).into();
        id.conversation = Sha256::digest(serde_json::to_vec(&p.record)?).into();
        id.encoding = Sha256::digest(b"qwen4exp.original-bpe").into();
        id.numerics = Sha256::digest(b"qwen4exp.bf16.f32-recurrent").into();
        id.sampling = Sha256::digest(b"greedy-lower-id").into();
        let features = if let Some(data) = &p.prepared {
            let m = &p.record["media"];
            let field = |k: &str| -> Result<[u8; 32]> {
                Ok(Sha256::digest(serde_json::to_vec(&m[k])?).into())
            };
            id.media = Some(cache::Media {
                content: field("content")?,
                grids: field("grid")?,
                frames: field("frames")?,
                projector: Sha256::digest(&projector).into(),
            });
            tower.as_mut().context("missing tower")?.forward(data)?
        } else {
            Vec::new()
        };
        let plan = cache::Plan::new(&id)?;
        let fingerprint = hex::encode(plan.fingerprint());
        let mut slot = Cache::allocate(
            plan,
            p.tokens.len() + case.generate,
            Backend::Metal(&device),
            1 << 30,
        )?;
        let mut remaining = features.as_slice();
        let mut token = 0;
        for tokens in p.tokens.chunks(requests.window) {
            let count = tokens
                .iter()
                .filter(|t| matches!(t.id, IMAGE_ID | VIDEO_ID))
                .count();
            let (here, tail) = remaining
                .split_at_checked(count * d.hidden)
                .context("short media")?;
            remaining = tail;
            let media = if requests.panel == "video" {
                Media {
                    image: &[],
                    video: here,
                }
            } else {
                Media {
                    image: here,
                    video: &[],
                }
            };
            let output = graph.step(
                &mut slot,
                &mut table,
                Window {
                    tokens,
                    media,
                    pending_limit: 512 << 20,
                    cancel: &cancel,
                },
            )?;
            ensure!(
                output.logits.len() == tokens.len() * VOCAB as usize,
                "not full vocabulary"
            );
            // Store the BF16 head losslessly, one row at a time. Refuse a
            // changed arithmetic path rather than rounding it for the proof.
            for row in output.logits.chunks_exact(VOCAB as usize) {
                packed.clear();
                for v in row {
                    let bits = v.to_bits();
                    ensure!(bits & 0xffff == 0, "head is not BF16");
                    packed.push(((bits >> 16) as u16).to_le());
                }
                let bytes = bytemuck::cast_slice(&packed);
                raw.write_all(bytes)?;
                digest.update(bytes);
            }
            token = next(&output.logits)?;
        }
        ensure!(remaining.is_empty(), "unused media");
        let mut generated = Vec::new();
        for i in 0..case.generate {
            generated.push(token);
            if EOS.contains(&token) || i + 1 == case.generate {
                break;
            }
            let c = slot.progress().target;
            let tokens = [Token {
                id: token,
                absolute: c.next_absolute,
                rope: [c.next_rope; 3],
                segment: 0,
                valid: true,
            }];
            token = next(
                &graph
                    .step(
                        &mut slot,
                        &mut table,
                        Window {
                            tokens: &tokens,
                            media: Media::default(),
                            pending_limit: 512 << 20,
                            cancel: &cancel,
                        },
                    )?
                    .logits,
            )?;
        }
        let decoded = tok.decode_bytes(&generated)?;
        let assistant =
            tok.parse_generated(&generated, case.chat.tools.as_deref().unwrap_or_default());
        results.push(
            json!({"plan":fingerprint,"rows":p.tokens.len(),"tokens":generated,
            "valid_utf8":std::str::from_utf8(&decoded).is_ok(), "assistant":assistant.ok(),
            "features_sha256":sha(bytemuck::cast_slice(&features))}),
        );
    }
    raw.sync_all()?;
    let receipt = json!({"schema":"hf2q.qwen4.c3.capture.v1","seal":seal,"panel_sha256":panel,
        "profile":d.profile,"model":hex::encode(d.model_set),"target":hex::encode(d.target_payload),
        "mtp":hex::encode(d.draft_payload),"projector":projector,"tokenizer":hex::encode(d.token_map),
        "weight_bytes":graph.weight_bytes(),"table":table.charge(),"logits":hex::encode(digest.finalize()),
        "cases":results});
    serde_json::to_writer_pretty(fs::File::create_new(out.join("receipt.json"))?, &receipt)?;
    Ok(())
}
