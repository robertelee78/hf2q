use super::*;

#[test]
#[ignore = "requires lossless 1214 DSpark and exclusive M5 Ultra"]
fn trained_interleaved_prefill() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded_with_rows(None, 32768, 8192)?;
    model.bind_wide_solo()?;
    let ids: Vec<u32> = (1000..16000).collect();
    let empty = &[] as &[ImageSpan];
    let seeds = [3, 1, 2, 0].map(|i| (i, &ids[i * 512..(i + 1) * 512], empty, Some(0)));
    model.serve_cohort(&seeds, Some(&draft))?;
    let anchors = (0..4)
        .map(|s| model.cache_at(s)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    for (slot, rows, left, live) in [(0, 4096, 4095, 3), (3, 8191, 0, 1)] {
        let tokens = &ids[2048..2048 + rows];
        let restore = |model: &mut Flash1017| -> Result<()> {
            model.release_encode_scratch();
            for (i, anchor) in anchors.iter().enumerate() {
                model.cache_at(i)?.restore(anchor)?;
            }
            Ok(())
        };
        restore(&mut model)?;
        let mut flight = None;
        assert!(model
            .prefill_slice(slot, 1, tokens, left, Some(&draft), &mut flight, &mut None, &[], &mut None)?
            .is_none());
        assert!(flight.is_some());
        assert!(model
            .prefill_slice(slot, 2, tokens, left, Some(&draft), &mut flight, &mut None, &[], &mut None)
            .is_err());
        assert_eq!(model.cache_at(slot)?.position(), 512);
        assert!(model.cache_at(slot)?.snapshot().is_err());
        assert!(draft.propose_at(&mut model, slot, 3476).is_err());
        let mut expected = None;
        for interrupted in [false, true] {
            restore(&mut model)?;
            let mut digest = Sha256::new();
            let tick = |model: &mut Flash1017, digest: &mut Sha256| -> Result<()> {
                let mut seeds = [None; 4];
                let req: Vec<_> = (0..4)
                    .filter(|&s| s != slot)
                    .take(live)
                    .map(|s| {
                        let offset = 12000 + 8 * s;
                        seeds[s] = Some(ids[offset]);
                        (s, &ids[offset..offset + 3], empty, None)
                    })
                    .collect();
                let proposal = draft.predict_cohort(model, seeds, [None; 4], false)?;
                for (tokens, confidence, _) in proposal.into_iter().flatten() {
                    digest.update(bytemuck::cast_slice::<_, u8>(
                        tokens.as_logical_slice::<i32>()?,
                    ));
                    digest.update(bytemuck::cast_slice::<_, u8>(
                        confidence.as_logical_slice::<f32>()?,
                    ));
                }
                let mut logits = [const { None }; 4];
                model.verify_cohort(&req, &draft, |s, y| {
                    logits[s] = Some(y);
                    Some(1 + s % 3)
                })?;
                for &(s, _, _, _) in &req {
                    digest.update(fingerprint(model, &draft, s, logits[s].as_ref())?);
                }
                Ok(())
            };
            let logits = if interrupted {
                let mut flight = None;
                let first = model.prefill_slice(slot, 3, tokens, left, Some(&draft), &mut flight, &mut None, &[], &mut None)?;
                assert!(first.is_none() && flight.is_some());
                tick(&mut model, &mut digest)?;
                loop {
                    let y = model.prefill_slice(slot, 3, tokens, left, Some(&draft), &mut flight, &mut None, &[], &mut None)?;
                    if flight.is_none() {
                        break y;
                    }
                    assert!(y.is_none());
                    assert_eq!(model.cache_at(slot)?.position(), 512);
                }
            } else {
                let mut y =
                    model.serve_cohort(&[(slot, tokens, empty, Some(left))], Some(&draft))?;
                tick(&mut model, &mut digest)?;
                y.remove(0)
            };
            digest.update(fingerprint(&mut model, &draft, slot, logits.as_ref())?);
            if left > 0 {
                let tail = &ids[2048 + rows..2048 + rows + left];
                let y = model.serve_cohort(&[(slot, tail, empty, Some(0))], Some(&draft))?;
                digest.update(fingerprint(&mut model, &draft, slot, y[0].as_ref())?);
            }
            let result: [u8; 32] = digest.finalize().into();
            if let Some(serial) = expected.replace(result) {
                assert_eq!(serial, result);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires lossless 1214 DSpark and exclusive M5 Ultra"]
fn trained_full_lane_replay() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded_with_rows(None, 32768, 8192)?;
    model.bind_wide_solo()?;
    let ids: Vec<u32> = (1000..1532).collect();
    model.serve_cohort(&[(3, &ids[..17], &[], Some(0))], Some(&draft))?;
    let anchor = model.cache_at(3)?.snapshot()?;
    // Replay can end at the checkpoint or leave two tokens before it.
    for left in [0, 2] {
        let mut expected = None;
        for optimized in [false, true] {
            model.release_encode_scratch();
            model.cache_at(3)?.restore(&anchor)?;
            joint::JOIN_NS.set(None);
            let early = joint::EARLY_JOIN.replace(!optimized);
            let gather = DISABLE_DIRECT_GATHER.replace(!optimized);
            let replay = model.serve_cohort(&[(3, &ids[17..529], &[], Some(left))], Some(&draft));
            joint::EARLY_JOIN.set(early);
            DISABLE_DIRECT_GATHER.set(gather);
            let replay = replay?;
            assert_eq!(
                joint::JOIN_NS.take().map(|(late, _)| late),
                optimized.then_some(false)
            );
            let mut digest = Sha256::new();
            digest.update(fingerprint(&mut model, &draft, 3, replay[0].as_ref())?);
            for part in [&ids[529..529 + left], &ids[529 + left..530 + left]] {
                if !part.is_empty() {
                    let out = model.serve_cohort(&[(3, part, &[], Some(0))], Some(&draft))?;
                    digest.update(fingerprint(&mut model, &draft, 3, out[0].as_ref())?);
                }
            }
            let actual = digest.finalize();
            assert_eq!(*expected.get_or_insert(actual), actual);
        }
    }
    Ok(())
}
