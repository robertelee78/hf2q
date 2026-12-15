//! Hardware receipts compare the actual mixed row matrix to same-cut G2
//! calls, including committed planes, not just the winning token.
use super::*;
use serde_json::json;
use std::{io::Write, time::Instant};

const VOCAB: usize = crate::core::qwen4_encoding::VOCAB as usize;
const PENDING: usize = 128 << 20;

fn window<'a>(tokens: &'a [Token], cancel: &'a AtomicBool) -> Window<'a> {
    Window {
        tokens,
        cancel,
        media: Media::default(),
        pending_limit: PENDING,
    }
}

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn planes(cache: &Cache) -> Result<BTreeMap<String, String>> {
    cache
        .plan()
        .planes()
        .iter()
        .map(|p| Ok((format!("{:?}", p.component), hash(cache.read(p.component)?))))
        .collect()
}

fn negative(
    graph: &mut Graph<'_>,
    table: &mut ple::Reader<'_>,
    slots: &mut [Cache],
    input: &[&[Token]],
    log: &mut fs::File,
) -> Result<()> {
    let stop = AtomicBool::new(false);
    let cancelled = AtomicBool::new(true);
    let before = slots.iter().map(planes).collect::<Result<Vec<_>>>()?;
    let tickets: Vec<_> = slots.iter().map(Cache::ticket).collect();
    for case in ["cancel", "wrong_position", "pending_limit"] {
        let mut lanes: Vec<_> = slots
            .iter_mut()
            .zip(input)
            .map(|(slot, tokens)| Lane {
                slot,
                window: window(tokens, &stop),
            })
            .collect();
        match case {
            "cancel" => lanes[1].window.cancel = &cancelled,
            "wrong_position" => lanes[2].window.tokens = input[2].get(1..).unwrap(),
            // Fail the *last* preparation, after other lanes have live, writable
            // destinations and every dispatch, including the head, has settled.
            _ => lanes[3].window.pending_limit = 0,
        }
        let err = graph
            .joint(&mut lanes, table, &stop)
            .err()
            .context("invalid lane committed")?;
        match case {
            "cancel" => ensure!(err.is::<Cancelled>(), "{err:#}"),
            "wrong_position" => ensure!(
                err.downcast_ref::<Refusal>() == Some(&Refusal::History),
                "{err:#}"
            ),
            _ => ensure!(err.to_string().contains("pending payload"), "{err:#}"),
        }
        ensure!(
            tickets.iter().copied().eq(slots.iter().map(Cache::ticket))
                && before == slots.iter().map(planes).collect::<Result<Vec<_>>>()?,
            "{case} published live state"
        );
        writeln!(
            log,
            "{}",
            json!({"case":case, "error":format!("{err:#}"), "unchanged":before})
        )?;
    }
    Ok(())
}

fn compare(official: bool) -> Result<()> {
    let name = if official { "official" } else { "tiny" };
    let path = env_path(if official {
        "HF2Q_QWEN4_FORWARD_OFFICIAL"
    } else {
        "HF2Q_QWEN4_FORWARD_TINY"
    })?;
    let source = Source::open(&path)?;
    let d = source.descriptor();
    let device = MlxDevice::new()?;
    let stop = AtomicBool::new(false);
    let p = Precision::Bf16;
    let mut log = fs::File::create_new(
        env_path("HF2Q_QWEN4_FORWARD_OUTPUT")?.join(format!("joint-{name}.jsonl")),
    )?;
    let mut graph = if official {
        source.load(&device, 72 << 30)?
    } else {
        source.map(&device, DType::BF16, 128 << 20, None)?
    };
    let mut table = source.table.load(
        ple::Placement::SsdPrefetch,
        ple::Envelope {
            budget: ple::Budget::observe(Some(&device), 16 << 30)?,
            tokens: 10,
            boundaries: 4,
            precision: p,
        },
        Some(&device),
        &stop,
    )?;
    let slots = || {
        (0..4)
            .map(|_| cache_for(&source, &device, p, 16))
            .collect::<Result<Vec<_>>>()
    };
    let mut solo = slots()?;
    let mut joint = slots()?;
    let prompts: Vec<Vec<_>> = (0..4)
        .map(|i| {
            (0..16)
                .map(|j| Token {
                    id: if j == 4 && i == 1 {
                        248044
                    } else {
                        103 + i * 41 + j * 3
                    },
                    absolute: j,
                    rope: [j, j + i, j + i * 2],
                    valid: true,
                    segment: 0,
                })
                .collect()
        })
        .collect();
    writeln!(
        log,
        "{}",
        json!({"schema":"hf2q.qwen4exp.joint.v1", "model_set":hex::encode(d.model_set),
            "profile":d.profile, "target":hex::encode(d.target_payload),
            "device":device.registry_id(), "weights":graph.weight_bytes(),
            "ple":table.charge(), "layers":d.block})
    )?;
    let mut tape = Tape::default();
    for (round, lengths) in [[1, 4, 2, 3], [1, 1, 1, 1], [0, 1, 5, 1], [2, 1, 1, 1]]
        .into_iter()
        .enumerate()
    {
        let inputs: Vec<_> = prompts
            .iter()
            .zip(&solo)
            .zip(lengths)
            .map(|((prompt, slot), n)| {
                let start = slot.progress().target.physical;
                &prompt[start..start + n]
            })
            .collect();
        if round == 1 && !official {
            let invalid: Vec<_> = prompts
                .iter()
                .zip(&solo)
                .map(|(prompt, slot)| {
                    let start = slot.progress().target.physical;
                    &prompt[start..start + 2]
                })
                .collect();
            negative(&mut graph, &mut table, &mut joint, &invalid, &mut log)?;
        }
        let tickets: Vec<_> = joint.iter().map(Cache::ticket).collect();
        let mut lanes: Vec<_> = joint
            .iter_mut()
            .zip(&inputs)
            .filter(|(_, tokens)| !tokens.is_empty())
            .map(|(slot, tokens)| Lane {
                slot,
                window: window(tokens, &stop),
            })
            .collect();
        let start = Instant::now();
        let out = graph.joint(&mut lanes, &mut table, &stop)?;
        let elapsed = start.elapsed().as_nanos();
        ensure!(
            out.width.head_rows == lanes.len()
                && out.width.rows == lengths.iter().sum::<usize>()
                && out.width.router_layers == d.block,
            "missing physical width"
        );
        writeln!(
            log,
            "{}",
            json!({"round":round, "rows_by_slot":lengths, "settled":out.width, "elapsed_ns":elapsed, "allocated_after_settle":device.metal_device().current_allocated_size()})
        )?;
        let mut offset = 0;
        let mut rank = 0;
        for i in 0..4 {
            let tokens = inputs[i];
            if tokens.is_empty() {
                ensure!(
                    joint[i].ticket() == tickets[i] && planes(&joint[i])? == planes(&solo[i])?,
                    "nonparticipant changed"
                );
                continue;
            }
            let expected = graph.step(&mut solo[i], &mut table, window(tokens, &stop))?;
            let key = format!("r{round}.s{i}");
            tape.indices.insert(
                format!("{key}.ids"),
                tokens.iter().map(|t| t.id as i64).collect(),
            );
            tape.indices
                .insert(format!("{key}.thw"), coordinates(tokens));
            let actual = &out.logits[rank * VOCAB..(rank + 1) * VOCAB];
            let control = &expected.logits[expected.logits.len() - VOCAB..];
            let end = offset + expected.pre_mixer.len();
            for (site, lhs, rhs) in [
                ("logits", actual, control),
                (
                    "pre_mixer",
                    &out.pre_mixer[offset..end],
                    &expected.pre_mixer[..],
                ),
            ] {
                tape.numbers
                    .insert(format!("{key}.{site}.joint"), lhs.to_vec());
                tape.numbers
                    .insert(format!("{key}.{site}.solo"), rhs.to_vec());
                writeln!(
                    log,
                    "{}",
                    json!({"site":format!("{key}.{site}"),"joint":hash(bytemuck::cast_slice(lhs)),"solo":hash(bytemuck::cast_slice(rhs)),"elements":lhs.len()})
                )?;
            }
            let a = planes(&joint[i])?;
            let b = planes(&solo[i])?;
            writeln!(
                log,
                "{}",
                json!({"site":format!("{key}.cache"), "joint":a, "solo":b, "committed":joint[i].progress().target.physical})
            )?;
            if a != b
                || joint[i].progress() != solo[i].progress()
                || bytemuck::cast_slice::<_, u8>(actual) != bytemuck::cast_slice::<_, u8>(control)
                || bytemuck::cast_slice::<_, u8>(&out.pre_mixer[offset..end])
                    != bytemuck::cast_slice::<_, u8>(&expected.pre_mixer)
            {
                tape.save(&format!("joint-{name}-mismatch"))?;
                anyhow::bail!("{key}: joint and solo differ");
            }
            offset = end;
            rank += 1;
        }
        ensure!(offset == out.pre_mixer.len() && rank * VOCAB == out.logits.len());
    }
    let mut kernels = vec![
        "grouped_delta_read_bf16",
        "grouped_delta_write_bf16",
        "grouped_delta_ple_bf16",
    ];
    let single = official && measure::scan(1);
    let multiple = official && measure::scan(5);
    if official {
        kernels.extend(["qsa_select", "qsa_reduce"]);
        // The solo controls visit one row, short tails and the five-row
        // window. Require identities for every selected pipeline, not one
        // generic pipeline that may never have been dispatched.
        if !single || !multiple {
            kernels.push("grouped_delta_scan_bf16");
        }
        if single {
            kernels.push("grouped_delta_scan_stripe");
        }
        if multiple {
            kernels.extend(["grouped_delta_scan_short", "grouped_delta_scan_wide"]);
        }
    }
    let mut pipelines = BTreeMap::new();
    for key in kernels {
        pipelines.insert(key, json!(graph.registry.pipeline_identity(key)?));
    }
    writeln!(
        log,
        "{}",
        json!({"pipelines":pipelines,"scan_grid":[single,multiple]})
    )?;
    tape.save(&format!("joint-{name}"))?;
    writeln!(
        log,
        "{}",
        json!({"complete":true,"rounds":4,"active_pairs":15})
    )?;
    Ok(())
}

#[test]
#[ignore = "requires converted B2 and Metal"]
fn packed_tiny() -> Result<()> {
    compare(false)
}

#[test]
#[ignore = "requires exclusive whole-model B1 admission and Metal"]
fn packed_official() -> Result<()> {
    compare(true)
}
