use super::*;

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
