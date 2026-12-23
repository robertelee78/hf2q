use super::*;
use crate::inference::models::deepseek4::engram::reader::EngramReadError;

#[test]
#[ignore = "requires Flash-1214 C9a, DSpark, HF2Q_GPU_BUSY=1 and exclusive M5 Ultra"]
fn trained_deferred_engram_upload() -> Result<()> {
    compare(false)
}

#[test]
#[ignore = "requires Flash-1214 C9a, DSpark, HF2Q_GPU_BUSY=1 and exclusive M5 Ultra"]
fn trained_split_verification() -> Result<()> {
    compare(true)
}

#[test]
#[ignore = "requires Flash-1214 C9a, DSpark and exclusive M5 Ultra"]
fn trained_solo_verify_carry() -> Result<()> {
    use super::super::super::super::forward_support::POISON_SCRATCH;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..3048).collect();
    let req = [1, 3].map(|slot| {
        let start = (slot - 1) * 512;
        (slot, &ids[start..start + 253], &[] as &[ImageSpan], Some(0))
    });
    model.serve_cohort(&req, Some(&draft))?;
    let one = model.cache_at(1)?.snapshot()?;
    let three = model.cache_at(3)?.snapshot()?;
    let schedule = [
        (3, 1, Some(1)),
        (3, 6, Some(2)),
        (3, 2, Some(1)),
        (3, 4, Some(4)),
        (3, 5, None),
        (3, 3, Some(2)),
        (1, 6, Some(3)),
        (1, 5, Some(5)),
    ];
    let mut expected = [None; 8];
    for fresh in [true, false] {
        model.release_encode_scratch();
        model.cache_at(1)?.restore(&one)?;
        model.cache_at(3)?.restore(&three)?;
        joint::CARRIED.set(0);
        for (i, (slot, width, keep)) in schedule.into_iter().enumerate() {
            if fresh {
                model.release_encode_scratch();
            }
            let start = model.cache_at(slot)?.position();
            let offset = start + (slot - 1) * 512;
            let req = [(slot, &ids[offset..offset + width], &[] as &[ImageSpan], None)];
            let mut draw = None;
            POISON_SCRATCH.set(!fresh);
            let result = model.verify_cohort(&req, &draft, |s, logits| {
                assert_eq!(s, slot);
                assert!(draw.replace(logits).is_none());
                keep
            });
            POISON_SCRATCH.set(false);
            result?;
            assert_eq!(model.cache_at(slot)?.position(), start + keep.unwrap_or(0));
            assert_eq!(model.encode_scratch.is_some(), keep.is_some());
            let logits = draw.context("missing solo draw")?;
            let digest = fingerprint(&mut model, &draft, slot, Some(&logits))?;
            assert_eq!(*expected[i].get_or_insert(digest), digest, "step {i}");
        }
        assert_eq!(joint::CARRIED.get(), if fresh { 0 } else { 5 });
    }
    let start = model.cache_at(1)?.position();
    model.reader.fail_next_read();
    let fault = [(1, &ids[1900..1906], &[] as &[ImageSpan], None)];
    let err = model
        .verify_cohort(&fault, &draft, |_, _| panic!("published failed target"))
        .err()
        .context("accepted read failure")?;
    assert!(matches!(
        err.downcast_ref::<EngramReadError>(),
        Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
    ));
    assert!(model.encode_scratch.is_none());
    assert_eq!(model.cache_at(1)?.position(), start);
    assert!(model.cache_at(1)?.snapshot().is_err());
    Ok(())
}

#[test]
#[ignore = "requires Flash-1214 C9a, DSpark, HF2Q_GPU_BUSY=1 and exclusive M5 Ultra"]
fn trained_solo_deferred_upload() -> Result<()> {
    compare_solo(false)
}

#[test]
#[ignore = "requires Flash-1214 C9a, DSpark, HF2Q_GPU_BUSY=1 and exclusive M5 Ultra"]
fn trained_solo_verify_submission() -> Result<()> {
    compare_solo(true)
}

fn compare_solo(submit: bool) -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..3048).collect();
    const BASE: usize = 1789;
    for start in (0..BASE).step_by(512) {
        let end = (start + 512).min(BASE);
        let req = [(2, &ids[start..end], &[] as &[ImageSpan], Some(BASE - end))];
        model.serve_cohort(&req, Some(&draft))?;
    }
    let anchor = model.cache_at(2)?.snapshot()?;
    for block in 0..13 {
        let mut expected = None;
        for control in [block % 2 == 0, block % 2 != 0] {
            let early = !submit && control;
            joint::HOLD_VERIFY.set(!submit || control);
            joint::VERIFY_SUBMITS.set(0);
            model.release_encode_scratch();
            model.cache_at(2)?.restore(&anchor)?;
            joint::EARLY_JOIN.set(early);
            joint::SPLIT_COUNT.set(0);
            let mut receipt = Sha256::new();
            // Warm the pool, then rotate widths to separate order from size.
            let mut widths = [2, 3, 4, 5, 6];
            let shift = block % widths.len();
            widths.rotate_left(shift);
            let mut pos = BASE;
            for (i, width) in std::iter::once(6).chain(widths).enumerate() {
                let keep = if i == 0 { 1 } else { width - 1 };
                let req = [(2, &ids[pos..pos + width], &[] as &[ImageSpan], None)];
                let mut draw = None;
                joint::JOIN_NS.set(None);
                let busy = mlx_native::gpu_busy_ns();
                let start = std::time::Instant::now();
                model.verify_cohort(&req, &draft, |slot, logits| {
                    assert_eq!(slot, 2);
                    assert!(draw.replace(logits).is_none());
                    Some(keep)
                })?;
                let wall = start.elapsed().as_nanos();
                let gpu = mlx_native::gpu_busy_ns() - busy;
                let (late, wait) = joint::JOIN_NS.take().context("missing Engram join")?;
                assert_ne!(late, early);
                assert!(gpu > 0, "set HF2Q_GPU_BUSY=1 for paired GPU intervals");
                pos += keep;
                assert_eq!(model.cache_at(2)?.position(), pos);
                let logits = draw.context("missing verifier draw")?;
                receipt.update(fingerprint(&mut model, &draft, 2, Some(&logits))?);
                if i != 0 && block != 0 {
                    let label = if submit { "SOLO_SUBMIT" } else { "SOLO_JOIN" };
                    eprintln!("{label} {block} {width} {control} {wall} {gpu} {wait}");
                }
            }
            joint::EARLY_JOIN.set(false);
            joint::HOLD_VERIFY.set(false);
            assert_eq!(joint::VERIFY_SUBMITS.get(), if submit && !control { 6 } else { 0 });
            assert_eq!(joint::SPLIT_COUNT.get(), 0);
            let digest = receipt.finalize();
            assert_eq!(expected.get_or_insert(digest), &digest);
        }
    }
    Ok(())
}

fn compare(split: bool) -> Result<()> {
    use super::super::super::super::forward_support::POISON_SCRATCH;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let source = |i: usize| &ids[i * 2048..(i + 1) * 2048];
    let order = [3, 1, 2, 0];
    const BASE: usize = 1789;
    for start in (0..BASE).step_by(512) {
        let end = (start + 512).min(BASE);
        let req = order.map(|i| {
            (
                i,
                &source(i)[start..end],
                &[] as &[ImageSpan],
                Some(BASE - end),
            )
        });
        model.serve_cohort(&req, Some(&draft))?;
    }
    let anchors = (0..4)
        .map(|i| model.cache_at(i)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    let restore = |model: &mut Flash1017| -> Result<()> {
        for (slot, anchor) in anchors.iter().enumerate() {
            model.cache_at(slot)?.restore(anchor)?;
        }
        Ok(())
    };
    let req = order.map(|i| (i, &source(i)[BASE..BASE + 6], &[] as &[ImageSpan], None));
    for n in 2..=4 {
        let mut expected = None;
        for block in 0..13 {
            for control in [block % 2 != 0, block % 2 == 0] {
                let early = !split && control;
                joint::DISABLE_TAILS.set(!split || control);
                joint::SPLIT_COUNT.set(0);
                restore(&mut model)?;
                joint::EARLY_JOIN.set(early);
                joint::JOIN_NS.set(None);
                let mut draws = [const { None }; 4];
                let busy = mlx_native::gpu_busy_ns();
                let start = std::time::Instant::now();
                model.verify_cohort(&req[..n], &draft, |slot, logits| {
                    assert!(draws[slot].replace(logits).is_none());
                    Some(6)
                })?;
                let wall = start.elapsed().as_nanos();
                let gpu = mlx_native::gpu_busy_ns() - busy;
                assert!(gpu > 0, "set HF2Q_GPU_BUSY=1 for paired GPU intervals");
                let (late, wait) = joint::JOIN_NS.take().context("no lead")?;
                assert_ne!(late, early);
                assert_eq!(
                    joint::SPLIT_COUNT.get(),
                    if split && !control { n } else { 0 }
                );
                let mut receipt = Sha256::new();
                for &slot in &order[..n] {
                    let logits = draws[slot].take().context("missing target draw")?;
                    assert_eq!(model.cache_at(slot)?.position(), BASE + 6);
                    receipt.update(fingerprint(&mut model, &draft, slot, Some(&logits))?);
                }
                assert!(draws.iter().all(Option::is_none));
                for &slot in &order[n..] {
                    let cache = model.cache_at(slot)?;
                    assert_eq!(cache.position(), BASE);
                    cache.write_image(&mut receipt)?;
                }
                let digest = hex::encode(receipt.finalize());
                assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
                if block > 0 {
                    let label = if split { "TAIL" } else { "JOIN" };
                    eprintln!("{label} {n} {block} {control} {wall} {gpu} {wait} {digest}");
                }
            }
        }
    }
    let keep = [Some(1), None, Some(3), Some(6)];
    let ragged = order.map(|i| {
        let width = [1, 4, 5, 6][i];
        (i, &source(i)[BASE..BASE + width], &[] as &[ImageSpan], None)
    });
    let mut expected = None;
    for control in [true, false] {
        let early = !split && control;
        joint::DISABLE_TAILS.set(!split || control);
        joint::SPLIT_COUNT.set(0);
        joint::EARLY_JOIN.set(early);
        if split && !control {
            // The first two groups are already in flight. Neither may
            // publish; the worker must explicitly drain both and layer zero.
            use mlx_native::command_timeline as clock;
            restore(&mut model)?;
            joint::FAIL_AFTER_TAILS.set(2);
            clock::set_enabled(true);
            let result =
                model.verify_cohort(&ragged, &draft, |_, _| panic!("published failed tail"));
            clock::set_enabled(false);
            joint::FAIL_AFTER_TAILS.set(0);
            let err = result.err().context("accepted a partial submission")?;
            assert!(err
                .to_string()
                .contains("injected failure after tail submission"));
            let spans = clock::drain();
            assert_eq!(spans.len(), 3);
            assert!(spans.iter().all(|c| c.completed && !c.waited_in_drain));
            for slot in order {
                let cache = model.cache_at(slot)?;
                assert_eq!(cache.position(), BASE);
                assert!(cache.snapshot().is_err());
            }
        }
        if !control {
            restore(&mut model)?;
            model.reader.fail_next_read();
            let fault = order.map(|i| (i, &source(i)[1900..1906], &[] as &[ImageSpan], None));
            let err = model
                .verify_cohort(&fault, &draft, |_, _| panic!("published failed target"))
                .err()
                .context("accepted read failure")?;
            assert!(matches!(
                err.downcast_ref::<EngramReadError>(),
                Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
            ));
            for slot in order {
                let cache = model.cache_at(slot)?;
                assert_eq!(cache.position(), BASE);
                assert!(cache.snapshot().is_err());
            }
        }
        restore(&mut model)?;
        let mut draws = [const { None }; 4];
        joint::JOIN_NS.set(None);
        POISON_SCRATCH.set(split && !control);
        model.verify_cohort(&ragged, &draft, |slot, logits| {
            assert!(draws[slot].replace(logits).is_none());
            keep[slot]
        })?;
        POISON_SCRATCH.set(false);
        assert_eq!(
            joint::SPLIT_COUNT.get(),
            // In physical order the 1- and 4-row slots share a command.
            if split && !control { 3 } else { 0 }
        );
        assert_ne!(
            joint::JOIN_NS.take().context("missing ragged lead")?.0,
            early
        );
        let mut receipt = Sha256::new();
        for slot in order {
            assert_eq!(
                model.cache_at(slot)?.position(),
                BASE + keep[slot].unwrap_or(0)
            );
            let logits = draws[slot].take().context("missing draw after recovery")?;
            receipt.update(fingerprint(&mut model, &draft, slot, Some(&logits))?);
        }
        let digest = receipt.finalize();
        assert_eq!(expected.get_or_insert(digest), &digest);
    }
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn trained_forecast_seed() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..1500).collect();
    model.serve_cohort(&[(2, &ids[..128], &[], Some(0))], Some(&draft))?;
    let anchor = model.cache_at(2)?.snapshot()?;
    let mut oracle = None;
    // The other arms settle the right or the wrong token at the same cursor.
    for ahead in [None, Some(0), Some(1)] {
        model.release_encode_scratch();
        model.cache_at(2)?.restore(&anchor)?;
        let mut pos = 128;
        let mut receipt = Sha256::new();
        for (i, width) in [6, 3, 1, 4, 5, 2, 6, 3].into_iter().enumerate() {
            if let Some(delta) = ahead {
                draft.predict_cohort(&mut model, [None, None, Some(ids[pos + delta]), None], [None; 4], true)?;
            }
            let keep = if i == 4 { None } else { Some(1.max(width - 1)) };
            let req = [(2, &ids[pos..pos + width], &[] as &[ImageSpan], None)];
            let mut draw = None;
            joint::USED_FORECAST_SEED.set(false);
            model.verify_cohort(&req, &draft, |slot, logits| {
                assert_eq!(slot, 2);
                assert!(draw.replace(logits).is_none());
                keep
            })?;
            // No carry into the first step or the step after cancellation.
            assert_eq!(
                joint::USED_FORECAST_SEED.get(),
                ahead == Some(0) && i != 0 && i != 5
            );
            pos += keep.unwrap_or(0);
            assert_eq!(model.cache_at(2)?.position(), pos);
            receipt.update(fingerprint(&mut model, &draft, 2, draw.as_ref())?);
        }
        let digest = receipt.finalize();
        assert_eq!(oracle.get_or_insert(digest), &digest);
    }
    Ok(())
}

#[test]
#[ignore = "requires Flash-1214 C9a, DSpark and exclusive M5 Ultra"]
fn trained_mixed_verification_bands() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let source = |slot: usize| &ids[slot * 2048..(slot + 1) * 2048];
    let order = [3, 1, 2, 0];
    let ends = [1789usize, 1791, 1792, 1790];
    for start in (0..1792).step_by(512) {
        let req = order.map(|s| {
            let end = ends[s].min(start + 512);
            (
                s,
                &source(s)[start..end],
                &[] as &[ImageSpan],
                Some(ends[s] - end),
            )
        });
        model.serve_cohort(&req, Some(&draft))?;
    }
    let anchors = (0..4)
        .map(|s| model.cache_at(s)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    // One complete group, two groups, then a singleton before a packed tail.
    // Cancel and reject rows on either side of a physical group boundary.
    for (widths, commands) in [
        ([2, 2, 1, 1], 1),
        ([1, 5, 4, 2], 2),
        ([6, 1, 2, 3], 2),
        ([6, 3, 3, 4], 3),
        ([4, 5, 3, 5], 4),
        // Move a cancelled, fully accepted or partially accepted span to
        // the front, including a cohort with physical slot zero absent.
        ([3, 5, 3, 5], 3),
        ([4, 3, 1, 3], 2),
        ([3, 1, 5, 3], 2),
        ([0, 3, 4, 3], 2),
    ] {
        let req = order.map(|s| {
            (
                s,
                &source(s)[ends[s]..ends[s] + widths[s]],
                &[] as &[ImageSpan],
                None,
            )
        });
        let mut reference = None;
        for grouped in [false, true] {
            for (slot, anchor) in anchors.iter().enumerate() {
                model.cache_at(slot)?.restore(anchor)?;
            }
            joint::DISABLE_TAILS.set(!grouped);
            joint::SPLIT_COUNT.set(0);
            let mut draws = [const { None }; 4];
            let keep = [Some(1), None, Some(widths[2]), Some(1)];
            let active = if widths[0] == 0 { 3 } else { 4 };
            model.verify_cohort(&req[..active], &draft, |slot, logits| {
                assert!(draws[slot].replace(logits).is_none());
                keep[slot]
            })?;
            joint::DISABLE_TAILS.set(false);
            assert_eq!(joint::SPLIT_COUNT.get(), if grouped { commands } else { 0 });
            let mut receipt = Sha256::new();
            for s in order {
                if widths[s] == 0 {
                    assert!(draws[s].is_none());
                    assert_eq!(model.cache_at(s)?.position(), ends[s]);
                    model.cache_at(s)?.write_image(&mut receipt)?;
                    continue;
                }
                assert_eq!(
                    model.cache_at(s)?.position(),
                    ends[s] + keep[s].unwrap_or(0)
                );
                let logits = draws[s].take().context("missing verified span")?;
                assert_eq!(logits.shape()[0], widths[s]);
                receipt.update(fingerprint(&mut model, &draft, s, Some(&logits))?);
            }
            let digest = receipt.finalize();
            assert_eq!(reference.get_or_insert(digest), &digest);
        }
    }
    Ok(())
}
