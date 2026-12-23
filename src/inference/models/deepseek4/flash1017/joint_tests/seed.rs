//! Same trained tokens and schedule through the serial capture oracle and
//! reordered cohorts. Hash full cache images, logits and proposal outputs.
use super::*;
use sha2::{Digest, Sha256};

mod late;
mod lead;

fn loaded() -> Result<(Flash1017, Draft)> {
    loaded_with_graft(None)
}

fn loaded_with_graft(graft: Option<graft::Bank>) -> Result<(Flash1017, Draft)> {
    loaded_for(graft, 4096)
}

fn loaded_for(graft: Option<graft::Bank>, context: usize) -> Result<(Flash1017, Draft)> {
    loaded_with_rows(graft, context, 2048)
}
fn loaded_with_rows(
    graft: Option<graft::Bank>,
    context: usize,
    rows: usize,
) -> Result<(Flash1017, Draft)> {
    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing C9a publication")?;
    let companion = bundle
        .manifest()
        .companions
        .iter()
        .find(|c| c.file.name == "dspark.gguf")
        .context("missing DSpark")?;
    let draft = GgufFile::open(&bundle.generation_dir().join(&companion.file.name))?;
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let text = &bundle.manifest().text;
    if graft.is_some() {
        assert_eq!(
            text.identity_sha256,
            "5371cf1051b889895dcae2ef1abea55d74336289daee7ac4daf7b90dfb574dbd"
        );
    }
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Engram")?;
    let identity = CacheIdentity {
        glp_sha256: None,
        graft_sha256: graft.as_ref().map(graft::Bank::digest),
        model_sha256: hex::decode(&text.identity_sha256)?.try_into().unwrap(),
        engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
            .try_into()
            .unwrap(),
        replay: ReplayPolicy::CedLastWindow,
        attention: AttentionPrecision::F16,
        flash_attention: true,
        stored_dense: false,
        output_head: OutputHead::Q8Group64,
        draft: DraftPolicy::Dspark {
            artifact_sha256: hex::decode(&companion.file.sha256)?.try_into().unwrap(),
            exact_rows: false,
            adaptive: true,
            depth: 5,
        },
    };
    let (mut model, draft) = Flash1017::load_dspark(
        gguf,
        &draft,
        GpuContext::new()?,
        identity,
        context,
        rows,
        Modifiers { graft, ..Default::default() },
    )?;
    model.provision_slots(4)?;
    Ok((model, draft))
}

mod interleave;
mod pipeline;

fn fingerprint(
    model: &mut Flash1017,
    draft: &Draft,
    slot: usize,
    logits: Option<&MlxBuffer>,
) -> Result<[u8; 32]> {
    let cache = model.cache_at(slot)?;
    let mut digest = Sha256::new();
    cache.write_image(&mut digest)?;
    let end = cache.position();
    let current = cache.progress();
    if let Some(logits) = logits {
        assert_eq!((current.draft, current.decoder), (end, end));
        let row = logits.as_logical_slice::<f32>()?;
        assert!(row.len() >= 100_000 && row.iter().all(|v| v.is_finite()));
        digest.update(bytemuck::cast_slice::<_, u8>(row));
        let candidate = draft.propose_at(model, slot, 3476)?;
        digest.update(bytemuck::cast_slice::<_, u8>(
            candidate.ids.as_logical_slice::<i32>()?,
        ));
        digest.update(bytemuck::cast_slice::<_, u8>(
            candidate.logits.as_logical_slice::<f32>()?,
        ));
        digest.update(bytemuck::cast_slice::<_, u8>(
            candidate.confidence.as_logical_slice::<f32>()?,
        ));
    } else {
        assert!(current.draft < end);
        assert!(draft.propose_at(model, slot, 3476).is_err());
    }
    Ok(digest.finalize().into())
}

#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn trained_joint_dspark_seeds() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let anchors = (0..4)
        .map(|i| model.cache_at(i)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 3072).collect();
    let schedule = [
        [(17, Some(0)), (17, Some(0)), (126, Some(0)), (201, Some(0))],
        [(60, Some(0)); 4],
        [(512, Some(896)); 4],
        [(512, Some(384)); 4],
        [(384, Some(0)); 4],
        [(1, None); 4],
        [(512, Some(384)), (384, Some(0)), (200, Some(0)), (1, None)],
        [(384, Some(0)), (1, None), (1, None), (1, None)],
    ];
    let tokens = |i: usize, off: usize, n: usize| &ids[i * 3072 + off..i * 3072 + off + n];
    let mut expected = vec![[[0u8; 32]; 4]; schedule.len()];
    for slot in 0..4 {
        model.cache().restore(&anchors[0])?;
        let mut pos = 0;
        let mut scratch = PromptScratch::default();
        for (index, lanes) in schedule.iter().enumerate() {
            let (n, remaining) = lanes[slot];
            let rows = tokens(slot, pos, n);
            let output = if let Some(left) = remaining {
                model.prompt_chunk(rows, &[], left, Some(&draft), &mut scratch)?
            } else {
                let (output, taps) = model.forward_with_taps(rows)?;
                draft.capture(&mut model, &taps, 0..n)?;
                Some(output)
            };
            expected[index][slot] = fingerprint(&mut model, &draft, 0, output.as_ref())?;
            pos += n;
        }
    }
    let restore = |model: &mut Flash1017| -> Result<()> {
        for (i, anchor) in anchors.iter().enumerate() {
            model.cache_at(i)?.restore(anchor)?;
        }
        Ok(())
    };
    restore(&mut model)?;
    let trio = [0, 1, 2].map(|i| (i, tokens(i, 0, 17), &[] as &[ImageSpan], Some(0)));
    assert!(model.serve_batch(&trio).is_err());
    for first in [0, 1] {
        restore(&mut model)?;
        // The second swap fails after slot zero has encoded its ring writes.
        joint::SWAP_SEEDS.set(Some(first));
        let swapped = model.serve_cohort(&trio, Some(&draft));
        joint::SWAP_SEEDS.set(None);
        assert!(
            format!("{:#}", swapped.err().context("foreign seed published")?)
                .contains("foreign DSpark seed")
        );
        for slot in 0..3 {
            let cache = model.cache_at(slot)?;
            assert_eq!(cache.position(), 0);
            assert!(cache.snapshot().is_err());
            assert!(draft.propose_at(&mut model, slot, 3476).is_err());
        }
    }
    for order in [[2, 0, 3, 1], [1, 3, 0, 2]] {
        restore(&mut model)?;
        let mut pos = [0; 4];
        for (index, lanes) in schedule.iter().enumerate() {
            let requests = order.map(|slot| {
                let (n, remaining) = lanes[slot];
                let input = tokens(slot, pos[slot], n);
                pos[slot] += n;
                (slot, input, &[] as &[ImageSpan], remaining)
            });
            let outputs = model.serve_cohort(&requests, Some(&draft))?;
            assert_eq!(outputs.len(), 4);
            for (slot, out) in order.into_iter().zip(&outputs) {
                let actual = fingerprint(&mut model, &draft, slot, out.as_ref())?;
                assert_eq!(actual, expected[index][slot], "slot {slot} step {index}");
            }
        }
    }
    restore(&mut model)?;
    check_draft_encode_groups(&mut model, &draft)
}

// Encode never consumes a draft seed. After grouping, require identical
// stale state, then exact Replay logits, draft windows and next proposals.
fn check_draft_encode_groups(model: &mut Flash1017, draft: &Draft) -> Result<()> {
    let stride = 2048 + ced::MIN_SPAN;
    let ids: Vec<u32> = (1000..1000 + 4 * stride as u32).collect();
    let active = [3, 1];
    for &slot in &active {
        model.serve_cohort(&[(slot, &ids[..17], &[], Some(0))], Some(draft))?;
    }
    let anchors = (0..4)
        .map(|i| model.cache_at(i)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    for (count, remaining, expected) in [(1, 2048, 1536), (1, stride, 2048), (2, stride, 1024)] {
        let lanes = &active[..count];
        let width = model
            .encode_group(2048 / count, remaining)
            .context("draft disabled whole Encode groups")?;
        assert_eq!(width, expected);
        let run = |model: &mut Flash1017, chunk: usize| -> Result<Vec<_>> {
            for (slot, anchor) in anchors.iter().enumerate() {
                model.cache_at(slot)?.restore(anchor)?;
            }
            let mut ledger = Vec::new();
            let mut pos = 0;
            while pos < width + 384 {
                let rows = if pos < width { chunk } else { 384 };
                let remaining = width + 384 - pos - rows;
                let requests = lanes
                    .iter()
                    .map(|&slot| {
                        let start = slot * stride + pos;
                        (
                            slot,
                            &ids[start..start + rows],
                            &[] as &[ImageSpan],
                            Some(remaining),
                        )
                    })
                    .collect::<Vec<_>>();
                let outputs = model.serve_cohort(&requests, Some(draft))?;
                pos += rows;
                if pos >= width {
                    assert_eq!(outputs.len(), count);
                    for (&slot, output) in lanes.iter().zip(&outputs) {
                        assert_eq!(output.is_some(), remaining == 0);
                        ledger.push(fingerprint(model, draft, slot, output.as_ref())?);
                    }
                }
            }
            Ok(ledger)
        };
        let fixed = run(model, 512)?;
        assert_eq!(run(model, width)?, fixed, "group width {width}");
    }
    Ok(())
}

// All target rows, including rejected guesses, must have the same logits as
// serial verification. Only the consumed prefix may affect the next round.
#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn trained_joint_dspark_verify() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    check_joint_verify(loaded()?)
}

#[test]
#[ignore = "exclusive M5 Ultra, MODEL=C9a Flash-1214 and KV_GRAFT=trained F3 donor"]
fn trained_graft_dspark_verify() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let donor = PathBuf::from(std::env::var_os("KV_GRAFT").context("set KV_GRAFT")?);
    let bank = graft::Bank::read(&donor, 4096)?;
    assert_eq!(bank.rows(), 15);
    assert_eq!(
        hex::encode(bank.digest()),
        "ca4c93e9d502017b5b86abe5f7081229d99537afbe86bda2f145a7da95a62b5f"
    );
    check_joint_verify(loaded_with_graft(Some(bank))?)
}

fn check_joint_verify((mut model, draft): (Flash1017, Draft)) -> Result<()> {
    let anchors = (0..4)
        .map(|i| model.cache_at(i)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let tokens = |slot: usize, pos: usize, n: usize| &ids[slot * 2048 + pos..slot * 2048 + pos + n];
    // (width, remaining prompt, consumed). None consumed cancels that decoder.
    let prompt = |n, left| (n, Some(left), None);
    let decoder = |n, keep| (n, None, Some(keep));
    let mut schedule = vec![[
        prompt(125, 0),
        prompt(126, 0),
        prompt(127, 0),
        prompt(124, 0),
    ]];
    for turn in 0..6 {
        schedule.push(std::array::from_fn(|slot| {
            decoder(6, 1 + (slot + turn) % 6)
        }));
    }
    schedule.extend([
        [decoder(1, 1), decoder(2, 1), decoder(3, 2), (6, None, None)],
        [
            decoder(5, 3),
            prompt(512, 384),
            decoder(4, 1),
            decoder(3, 3),
        ],
        [decoder(3, 1), prompt(384, 0), decoder(6, 6), decoder(2, 1)],
        [decoder(2, 2), decoder(5, 2), decoder(1, 1), decoder(6, 4)],
        [decoder(1, 1), (1, None, None), decoder(1, 1), decoder(1, 1)],
        [prompt(1, 0), (1, None, None), decoder(1, 1), prompt(1, 0)],
        [prompt(1, 0); 4],
        [decoder(1, 1); 4],
    ]);
    let mut expected = vec![[[0u8; 32]; 4]; schedule.len()];
    for slot in 0..4 {
        model.cache().restore(&anchors[0])?;
        let mut scratch = PromptScratch::default();
        for (index, lanes) in schedule.iter().enumerate() {
            let (width, remaining, keep) = lanes[slot];
            let rows = tokens(slot, model.cache().position(), width);
            let out = if let Some(left) = remaining {
                model.prompt_chunk(rows, &[], left, Some(&draft), &mut scratch)?
            } else {
                let anchor = model.cache().snapshot()?;
                let (logits, taps, pools) = model.verify_block(rows, false, Some(&draft))?;
                if let Some(n) = keep {
                    if n < width {
                        model.cache().retain_verified(&anchor, n, pools)?;
                    }
                    draft.capture(&mut model, &taps, 0..n)?;
                } else {
                    model.cache().restore(&anchor)?;
                }
                Some(logits)
            };
            if slot == 0 && index == 0 {
                let row = out.as_ref().context("missing first prompt logits")?;
                let bytes = bytemuck::cast_slice::<_, u8>(row.as_logical_slice::<f32>()?);
                eprintln!("serial prompt logits {}", hex::encode(Sha256::digest(bytes)));
            }
            expected[index][slot] = fingerprint(&mut model, &draft, 0, out.as_ref())?;
        }
    }
    for order in [[3, 0, 1, 2], [1, 2, 3, 0]] {
        for (slot, anchor) in anchors.iter().enumerate() {
            model.cache_at(slot)?.restore(anchor)?;
        }
        let mut positions = [0; 4];
        for (index, lanes) in schedule.iter().enumerate() {
            let requests = order.map(|slot| {
                let (n, remaining, keep) = lanes[slot];
                let input = tokens(slot, positions[slot], n);
                positions[slot] += if remaining.is_some() {
                    n
                } else {
                    keep.unwrap_or(0)
                };
                (slot, input, &[] as &[ImageSpan], remaining)
            });
            let mut seen = [false; 4];
            let mut draws = [const { None }; 4];
            // Force the private projection fault on a nonzero slot with a
            // rejected suffix. Only the surviving rows may be recomputed.
            joint::REJECT_PROJECTION.set((index == 1 && order[0] == 3).then_some(2));
            joint::PACKED_VERIFY.set(0);
            let outputs = model.verify_cohort(&requests, &draft, |slot, logits| {
                assert!(!seen[slot] && lanes[slot].1.is_none());
                seen[slot] = true;
                assert_eq!(logits.shape()[0], lanes[slot].0);
                draws[slot] = Some(logits);
                lanes[slot].2
            });
            joint::REJECT_PROJECTION.set(None);
            let outputs = outputs?;
            let singleton = lanes.iter().all(|&(n, _, _)| n == 1);
            assert_eq!(joint::PACKED_VERIFY.get(), usize::from(singleton));
            for (slot, out) in order.into_iter().zip(&outputs) {
                assert_eq!(seen[slot], lanes[slot].1.is_none());
                assert_eq!(model.cache_at(slot)?.position(), positions[slot]);
                let actual = fingerprint(
                    &mut model,
                    &draft,
                    slot,
                    draws[slot].as_ref().or(out.as_ref()),
                )?;
                assert_eq!(actual, expected[index][slot], "slot {slot} step {index}");
            }
        }
    }
    let sparse = [3, 1].map(|i| (i, tokens(i, 1000, 3), &[] as &[ImageSpan], None));
    let images = |model: &mut Flash1017| -> Result<Vec<[u8; 32]>> {
        (0..4)
            .map(|slot| {
                let mut digest = Sha256::new();
                model.cache_at(slot)?.write_image(&mut digest)?;
                Ok(digest.finalize().into())
            })
            .collect()
    };
    let before = images(&mut model)?;
    for invalid in [0, 4] {
        let error = model.verify_cohort(&sparse, &draft, |slot, _| {
            Some(if slot == 3 { invalid } else { 2 })
        });
        assert!(
            format!("{:#}", error.err().context("accepted invalid width")?)
                .contains("invalid DSpark consumption")
        );
        assert_eq!(images(&mut model)?, before);
    }
    // Both parity phases, both sides of the ring wrap, sparse slots.
    // A bad width rejects the entire transaction; cancellation can restore
    // one slot without revoking its neighbour's state.
    for pos in [127, 128] {
        for (i, a) in anchors.iter().enumerate() {
            model.cache_at(i)?.restore(a)?;
        }
        let prompt = [3, 1].map(|i| (i, tokens(i, 0, pos), &[] as &[ImageSpan], Some(0)));
        model.serve_cohort(&prompt, Some(&draft))?;
        let before = images(&mut model)?;
        let single = [3, 1].map(|i| (i, tokens(i, pos, 1), &[] as &[ImageSpan], None));
        for invalid in [0, 2] {
            let result = model.verify_cohort(&single, &draft, |i, _| {
                Some(if i == 1 { invalid } else { 1 })
            });
            assert!(format!(
                "{:#}",
                result.err().context("accepted invalid singleton width")?
            )
            .contains("invalid DSpark consumption"));
            assert_eq!(images(&mut model)?, before);
        }
        model.verify_cohort(&single, &draft, |i, _| (i == 3).then_some(1))?;
        let after = images(&mut model)?;
        assert_eq!(after[1], before[1]);
        assert_eq!(model.cache_at(3)?.position(), pos + 1);
        assert_eq!(model.cache_at(1)?.position(), pos);
    }
    let oversized = [(3, tokens(3, 0, 7), &[] as &[ImageSpan], None)];
    assert!(model
        .verify_cohort(&oversized, &draft, |_, _| unreachable!())
        .is_err());
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn trained_short_query_overlap() -> Result<()> {
    use super::super::index::OPEN_GATHERS;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded_for(None, 40_960)?;
    let end = 32_768;
    let ids: Vec<u32> = (1000..1000 + end as u32 + 6).collect();
    let mut pos = 0;
    while pos < end {
        let rows = model.encode_group(2048, end - pos).unwrap_or(512);
        let (run, suffix) = ids[pos..end].split_at(rows);
        model.encode_solo(0, run, suffix, Some(&draft))?;
        pos += rows;
    }
    let anchor = model.cache_at(0)?.snapshot()?;
    for width in 2..=6 {
        let mut expected = None;
        for enabled in [false, true] {
            model.release_encode_scratch();
            model.cache_at(0)?.restore(&anchor)?;
            let lane = [(0, &ids[end..end + width], &[] as &[ImageSpan], None)];
            let mut draw = None;
            OPEN_GATHERS.set(enabled.then_some(0));
            let result = model.verify_cohort(&lane, &draft, |slot, logits| {
                assert_eq!(slot, 0);
                assert!(draw.replace(logits).is_none());
                Some(width - 1)
            });
            let opened = OPEN_GATHERS.replace(Some(0)).unwrap_or(0);
            result?;
            assert_eq!(opened > 0, enabled && width <= 4);
            assert_eq!(model.cache_at(0)?.position(), end + width - 1);
            let logits = draw.context("missing verifier draw")?;
            let digest = fingerprint(&mut model, &draft, 0, Some(&logits))?;
            assert_eq!(expected.get_or_insert(digest), &digest);
        }
    }
    Ok(())
}
