use super::super::super::super::forward_support::POISON_SCRATCH;
use super::*;

#[test]
#[ignore = "exclusive M5 Ultra, MODEL=C9a Flash-1214 with DSpark"]
fn trained_joint_proposal_pipeline() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, draft) = loaded()?;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let starts = [1699, 1696, 1697, 1700];
    let source = |slot: usize| &ids[slot * 2048..(slot + 1) * 2048];
    for start in (0..1700).step_by(512) {
        let req = [3, 1, 2, 0].map(|slot| {
            let end = (start + 512).min(starts[slot]);
            (
                slot,
                &source(slot)[start..end],
                &[] as &[ImageSpan],
                Some(starts[slot] - end),
            )
        });
        model.serve_cohort(&req, Some(&draft))?;
    }
    let image = |model: &mut Flash1017| -> Result<_> {
        let mut hash = Sha256::new();
        for slot in 0..4 {
            model.cache_at(slot)?.write_image(&mut hash)?;
        }
        Ok(hash.finalize())
    };
    let before = image(&mut model)?;
    let allocated =
        |model: &Flash1017| model.ctx.device().metal_device().current_allocated_size() as u64;
    let mut single = 0;
    for n in 1..=4 {
        for trial in 0..24 {
            let seeds = std::array::from_fn(|slot| {
                ((slot + trial) % 4 < n).then_some(source(slot)[starts[slot] + trial])
            });
            if trial == 0 {
                draft::FAIL_AFTER_SUBMIT.set(true);
                let failed = draft.predict_cohort(&mut model, seeds, [None; 4], false);
                draft::FAIL_AFTER_SUBMIT.set(false);
                if std::env::var_os("MLX_UNRETAINED_REFS").is_some() {
                    // The synchronous fallback never submitted a prefix.
                    assert_eq!(failed?.iter().flatten().count(), n);
                } else {
                    assert_eq!(failed.err().unwrap().to_string(), "injected proposal failure");
                }
                assert_eq!(image(&mut model)?, before);
            }
            let mut digest = None;
            for joint in [trial % 2 == 0, trial % 2 != 0] {
                for pass in 0..5 {
                    POISON_SCRATCH.set(pass == 0);
                    let start = std::time::Instant::now();
                    let outputs = if joint {
                        draft.predict_cohort(&mut model, seeds, [None; 4], false)?
                    } else {
                        let mut out = [const { None }; 4];
                        for (slot, seed) in seeds.into_iter().enumerate() {
                            if let Some(token) = seed {
                                out[slot] = Some(draft.predict_at(&mut model, slot, token, None, false)?);
                            }
                        }
                        out
                    };
                    let ns = start.elapsed().as_nanos();
                    POISON_SCRATCH.set(false);
                    let mut hash = Sha256::new();
                    for (seed, output) in seeds.into_iter().zip(outputs) {
                        assert_eq!(seed.is_some(), output.is_some());
                        if let Some((ids, scores, _)) = output {
                            let ids = ids.as_logical_slice::<i32>()?;
                            let scores = scores.as_logical_slice::<f32>()?;
                            assert_eq!(ids[0] as u32, seed.unwrap());
                            assert_eq!((ids.len(), scores.len()), (6, 5));
                            hash.update(bytemuck::cast_slice::<_, u8>(ids));
                            hash.update(bytemuck::cast_slice::<_, u8>(scores));
                        }
                    }
                    let actual = hash.finalize();
                    assert_eq!(*digest.get_or_insert(actual), actual);
                    if pass >= 2 {
                        eprintln!("PIPE {n} {trial} {joint} {ns} {}", hex::encode(actual));
                    }
                }
            }
            assert_eq!(image(&mut model)?, before);
        }
        let current = allocated(&model);
        if n == 1 {
            single = current;
        }
        let pool = model.proposal_pool.as_ref().unwrap();
        let bytes = pool.free_bytes();
        let roots = pool.free_count();
        eprintln!("RETAINED {n} {bytes} {current} roots={roots}");
        assert!(current.saturating_sub(single) <= (n as u64 - 1) * (48 << 20));
    }
    Ok(())
}
