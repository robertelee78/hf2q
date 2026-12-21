use super::*;

#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn trained_packed_dspark_lead() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let order = [3, 1, 2, 0];
    let source = |i: usize| &ids[i * 2048..(i + 1) * 2048];
    const BASE: usize = 1700;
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
    for n in 2..=4 {
        let mut expected = None;
        for block in 0..12 {
            for disabled in [block % 2 == 0, block % 2 != 0] {
                for (slot, anchor) in anchors.iter().enumerate() {
                    model.cache_at(slot)?.restore(anchor)?;
                }
                joint::DISABLE_PACKED_LEAD.set(disabled);
                joint::PACKED_LEADS.set(0);
                joint::PACKED_VERIFY.set(0);
                let mut elapsed = [0; 2];
                let mut receipt = Sha256::new();
                for (pos, duration) in (BASE..).zip(&mut elapsed) {
                    let req =
                        order.map(|i| (i, &source(i)[pos..pos + 1], &[] as &[ImageSpan], None));
                    let mut draws = [const { None }; 4];
                    let timer = std::time::Instant::now();
                    model.verify_cohort(&req[..n], &draft, |slot, logits| {
                        assert!(draws[slot].replace(logits).is_none());
                        Some(1)
                    })?;
                    *duration = timer.elapsed().as_nanos();
                    for &slot in &order[..n] {
                        let logits = draws[slot].take().context("missing target draw")?;
                        assert_eq!(model.cache_at(slot)?.position(), pos + 1);
                        receipt.update(fingerprint(&mut model, &draft, slot, Some(&logits))?);
                    }
                    assert!(draws.iter().all(Option::is_none));
                    for &slot in &order[n..] {
                        let cache = model.cache_at(slot)?;
                        assert_eq!(cache.position(), BASE);
                        cache.write_image(&mut receipt)?;
                    }
                }
                assert_eq!(joint::PACKED_VERIFY.get(), 2);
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

#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn trained_packed_dspark_prompt() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let order = [3, 1, 2, 0];
    let source = |i: usize| &ids[i * 2048..(i + 1) * 2048];
    const BASE: usize = 1730;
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
    for decoders in 0..4 {
        let mut expected = None;
        for block in 0..8 {
            for disabled in [block % 2 == 0, block % 2 != 0] {
                for (i, anchor) in anchors.iter().enumerate() {
                    model.cache_at(i)?.restore(anchor)?;
                }
                let requests = order.map(|i| {
                    (
                        i,
                        &source(i)[BASE..BASE + 1],
                        &[] as &[ImageSpan],
                        (i >= decoders).then_some(0),
                    )
                });
                joint::DISABLE_PACKED_PROMPT.set(disabled);
                joint::PACKED_VERIFY.set(0);
                let mut draws = [const { None }; 4];
                let timer = std::time::Instant::now();
                let out = model.verify_cohort(&requests, &draft, |slot, logits| {
                    assert!(slot < decoders && draws[slot].replace(logits).is_none());
                    Some(1)
                })?;
                let ns = timer.elapsed().as_nanos();
                joint::DISABLE_PACKED_PROMPT.set(false);
                assert_eq!(joint::PACKED_VERIFY.get(), usize::from(!disabled));
                let mut receipt = Sha256::new();
                for (slot, prompt) in order.into_iter().zip(&out) {
                    assert_eq!(prompt.is_some(), slot >= decoders);
                    assert_eq!(draws[slot].is_some(), slot < decoders);
                    let logits = draws[slot].as_ref().or(prompt.as_ref());
                    receipt.update(fingerprint(&mut model, &draft, slot, logits)?);
                }
                let digest = hex::encode(receipt.finalize());
                assert_eq!(expected.get_or_insert_with(|| digest.clone()), &digest);
                eprintln!("MIXED {decoders} {block} {disabled} {ns} {digest}");
            }
        }
    }
    Ok(())
}
