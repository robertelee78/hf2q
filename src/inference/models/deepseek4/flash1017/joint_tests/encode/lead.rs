use super::*;

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_single_lane_encode_lead() -> Result<()> {
    use super::super::super::super::forward_support::POISON_SCRATCH;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(4096)?;
    let anchor = model.cache_at(3)?.snapshot()?;
    let ids: Vec<u32> = (1000..4456).collect();
    for rows in [512, 1536] {
        let mut expected = None;
        for pair in 0..=6 {
            for early in [pair % 2 == 0, pair % 2 != 0] {
                model.release_encode_scratch();
                model.cache_at(3)?.restore(&anchor)?;
                let mut digest = Sha256::new();
                let mut elapsed = 0;
                let mut wait = 0;
                for i in 0..=2 {
                    let replay = i == 2;
                    let start = i * rows;
                    let end = start + if replay { 384 } else { rows };
                    let part = &ids[start..end];
                    let remaining = 2 * rows + 384 - end;
                    joint::JOIN_NS.set(None);
                    joint::EARLY_JOIN.set(early);
                    let poison = POISON_SCRATCH.replace(pair == 0);
                    let timer = std::time::Instant::now();
                    let res = model.serve_batch(&[(3, part, &[], Some(remaining))]);
                    let duration = timer.elapsed().as_nanos();
                    POISON_SCRATCH.set(poison);
                    joint::EARLY_JOIN.set(false);
                    let mut out = res?;
                    let join = joint::JOIN_NS.take();
                    assert_eq!(join.is_some(), !early && !replay);
                    if let Some((late, ns)) = join {
                        assert!(!late);
                        wait += ns;
                    }
                    if replay {
                        let logits = out.pop().flatten().context("missing replay logits")?;
                        digest.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
                    } else {
                        assert!(out[0].is_none());
                        elapsed += duration;
                    }
                    model.cache_at(3)?.write_image(&mut digest)?;
                }
                let digest = hex::encode(digest.finalize());
                assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
                eprintln!("ENCODE_LEAD {rows} {pair} {early} {elapsed} {wait} {digest}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_solo_engram_preview() -> Result<()> {
    use super::super::super::super::forward_support::POISON_SCRATCH;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(8192)?;
    let anchor = model.cache_at(2)?.snapshot()?;
    let ids: Vec<u32> = (1000..1000 + 3 * 2048 + 384).collect();
    let mut expected = None;
    for pair in 0..=4 {
        for ahead in [pair % 2 == 0, pair % 2 != 0] {
            model.release_encode_scratch();
            model.cache_at(2)?.restore(&anchor)?;
            let mut digest = Sha256::new();
            let mut elapsed = 0;
            for (i, part) in ids.chunks(2048).enumerate() {
                let suffix = &ids[i * 2048 + part.len()..];
                let replay = suffix.is_empty();
                joint::JOIN_NS.set(None);
                let poison = POISON_SCRATCH.replace(pair == 0);
                let timer = std::time::Instant::now();
                let res = if ahead && !replay {
                    model.encode_solo(2, part, suffix, None)
                } else {
                    model.serve_batch(&[(2, part, &[], Some(suffix.len()))])
                };
                let ns = timer.elapsed().as_nanos();
                POISON_SCRATCH.set(poison);
                let mut out = res?;
                if replay {
                    let logits = out.pop().flatten().context("missing replay logits")?;
                    digest.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
                    assert!(model.encode_scratch.is_none());
                } else {
                    elapsed += ns;
                    assert!(out[0].is_none());
                    assert_eq!(joint::JOIN_NS.take().is_some(), !ahead || i == 0);
                    assert_eq!(model.encode_scratch.as_ref().unwrap().primed, ahead && i < 2);
                }
                model.cache_at(2)?.write_image(&mut digest)?;
            }
            let digest = hex::encode(digest.finalize());
            assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
            eprintln!("ENCODE_PREVIEW {pair} {ahead} {elapsed} {digest}");
        }
    }

    // Same width and cursor with different text must never consume stale rows.
    model.cache_at(2)?.restore(&anchor)?;
    model.encode_solo(2, &ids[..2048], &ids[2048..], None)?;
    let wrong = model.serve_batch(&[(2, &ids[..2048], &[], Some(384))]);
    assert!(matches!(wrong, Err(e) if e.to_string().contains("Engram lookahead mismatch")));
    assert!(model.encode_scratch.is_none());
    assert_eq!(model.cache_at(2)?.position(), 2048);
    // A scheduling change may subdivide the next group without changing IDs.
    model.cache_at(2)?.restore(&anchor)?;
    model.encode_solo(2, &ids[..2048], &ids[2048..], None)?;
    joint::JOIN_NS.set(None);
    model.serve_batch(&[(2, &ids[2048..2560], &[], Some(ids.len() - 2560))])?;
    assert!(joint::JOIN_NS.take().is_some());
    assert!(!model.encode_scratch.as_ref().unwrap().primed);
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text, HF2Q_GPU_BUSY=1 and exclusive M5 Ultra"]
fn trained_primed_encode_lead() -> Result<()> {
    use super::super::super::super::forward_support::POISON_SCRATCH;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(8192)?;
    let anchor = model.cache_at(3)?.snapshot()?;
    let ids: Vec<u32> = (1000..1512).cycle().take(3 * 2048 + 384).collect();
    let mut expected = None;
    for pair in 0..=8 {
        for lead in [pair % 2 == 0, pair % 2 != 0] {
            model.cache_at(3)?.restore(&anchor)?;
            let mut digest = Sha256::new();
            let mut wall = [0; 2];
            let mut gpu = [0; 2];
            for i in 0..3 {
                let (tokens, suffix) = ids[i * 2048..].split_at(2048);
                let poison = POISON_SCRATCH.replace(pair == 0);
                // Both arms overlap the first read. Only vary submission
                // on the two primed groups, with and without a next read.
                joint::EARLY_JOIN.set(i != 0 && !lead);
                let before = mlx_native::gpu_busy_ns();
                let start = std::time::Instant::now();
                let res = model.encode_solo(3, tokens, suffix, None);
                let elapsed = start.elapsed().as_nanos();
                let busy = mlx_native::gpu_busy_ns() - before;
                joint::EARLY_JOIN.set(false);
                POISON_SCRATCH.set(poison);
                assert!(res?[0].is_none());
                if i != 0 {
                    wall[i - 1] = elapsed;
                    gpu[i - 1] = busy;
                    assert!(busy > 0, "set HF2Q_GPU_BUSY=1");
                }
                model.cache_at(3)?.write_image(&mut digest)?;
            }
            let bytes = model.encode_scratch.as_ref().unwrap().pool.free_bytes();
            let mut out = model.serve_batch(&[(3, &ids[6144..], &[], Some(0))])?;
            let logits = out.pop().flatten().context("missing replay logits")?;
            digest.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
            model.cache_at(3)?.write_image(&mut digest)?;
            let digest = hex::encode(digest.finalize());
            assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
            eprintln!("PRIMED_LEAD {pair} {lead} {wall:?} {gpu:?} {bytes} {digest}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_compact_solo_encode() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(8192)?;
    let anchor = model.cache_at(3)?.snapshot()?;
    let ids: Vec<u32> = (2000..2000 + 3 * 2048 + 384).collect();
    let mut expected = None;
    for pair in 0..=6 {
        for direct in [pair % 2 == 0, pair % 2 != 0] {
            model.cache_at(3)?.restore(&anchor)?;
            let mut digest = Sha256::new();
            let mut elapsed = [0; 3];
            for (i, ns) in elapsed.iter_mut().enumerate() {
                let (tokens, suffix) = ids[i * 2048..].split_at(2048);
                let old = DISABLE_DIRECT_GATHER.replace(!direct);
                let start = std::time::Instant::now();
                let encoded = model.encode_solo(3, tokens, suffix, None);
                *ns = start.elapsed().as_nanos();
                DISABLE_DIRECT_GATHER.set(old);
                assert!(encoded?[0].is_none());
                model.cache_at(3)?.write_image(&mut digest)?;
                let scratch = model.encode_scratch.as_mut().context("missing scratch")?;
                assert_eq!(scratch.residual.is_some(), direct);
                if let Some(state) = &mut scratch.residual {
                    assert_eq!(state.dtype(), DType::BF16);
                    if pair == 0 {
                        state.as_mut_slice::<u16>()?.fill(0x7fc0);
                    }
                }
            }
            let mut out = model.serve_batch(&[(3, &ids[6144..], &[], Some(0))])?;
            assert!(model.encode_scratch.is_none());
            let logits = out.pop().flatten().context("missing Replay logits")?;
            digest.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
            model.cache_at(3)?.write_image(&mut digest)?;
            let digest = hex::encode(digest.finalize());
            assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
            eprintln!("COMPACT_SOLO {pair} {direct} {elapsed:?} {digest}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_packed_engram_lead() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(4096)?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let source = |i: usize| &ids[i * 2048..(i + 1) * 2048];
    let order = [3, 1, 2, 0];
    let starts = [1700, 1697, 1698, 1699];
    for start in (0..1700).step_by(512) {
        let req = order.map(|i| {
            let end = (start + 512).min(starts[i]);
            (
                i,
                &source(i)[start..end],
                &[] as &[ImageSpan],
                Some(starts[i] - end),
            )
        });
        model.serve_batch(&req)?;
    }
    let anchors = (0..4)
        .map(|i| model.cache_at(i)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    for n in 2..=4 {
        let mut expected = None;
        for block in 0..12 {
            for disabled in [block % 2 == 0, block % 2 != 0] {
                joint::DISABLE_PACKED_LEAD.set(disabled);
                joint::PACKED_LEADS.set(0);
                for (i, anchor) in anchors.iter().enumerate() {
                    model.cache_at(i)?.restore(anchor)?;
                }
                let mut receipt = Sha256::new();
                let mut elapsed = [0; 2];
                for (offset, remaining) in [None, Some(0)].into_iter().enumerate() {
                    let req = order.map(|i| {
                        let start = starts[i] + offset;
                        (
                            i,
                            &source(i)[start..start + 1],
                            &[] as &[ImageSpan],
                            remaining,
                        )
                    });
                    let timer = std::time::Instant::now();
                    let outputs = model.serve_batch(&req[..n])?;
                    elapsed[offset] = timer.elapsed().as_nanos();
                    assert_eq!(outputs.len(), n);
                    for out in outputs {
                        let logits = out.context("missing logits")?;
                        let y = logits.as_logical_slice::<f32>()?;
                        assert!(y.len() >= 100_000 && y.iter().all(|v| v.is_finite()));
                        receipt.update(bytemuck::cast_slice(y));
                    }
                    for &slot in &order {
                        let cache = model.cache_at(slot)?;
                        let advanced = if order[..n].contains(&slot) {
                            offset + 1
                        } else {
                            0
                        };
                        assert_eq!(cache.position(), starts[slot] + advanced);
                        assert_eq!(cache.progress().decoder, cache.position());
                        cache.write_image(&mut receipt)?;
                    }
                }
                assert_eq!(joint::PACKED_LEADS.get(), if disabled { 0 } else { 2 });
                let digest = hex::encode(receipt.finalize());
                assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
                eprintln!(
                    "LEAD {n} {block} {disabled} {} {} {digest}",
                    elapsed[0], elapsed[1]
                );
            }
        }
    }
    joint::DISABLE_PACKED_LEAD.set(false);
    Ok(())
}
