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
            if split && !control { 4 } else { 0 }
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
