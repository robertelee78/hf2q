use super::*;
use sha2::{Digest, Sha256};

mod lead;

fn served_model(context: usize) -> Result<Flash1017> {
    served_with_rows(context, 2048)
}

fn served_with_rows(context: usize, rows: usize) -> Result<Flash1017> {
    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing C9a publication")?;
    let text = &bundle.manifest().text;
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Engram")?;
    let identity = CacheIdentity {
        glp_sha256: None,
        graft_sha256: None,
        model_sha256: hex::decode(&text.identity_sha256)?
            .try_into()
            .expect("SHA-256"),
        engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
            .try_into()
            .expect("SHA-256"),
        replay: ReplayPolicy::CedLastWindow,
        attention: AttentionPrecision::F16,
        flash_attention: true,
        stored_dense: false,
        output_head: OutputHead::Q8Group64,
        draft: DraftPolicy::Disabled,
    };
    let mut model = Flash1017::load(gguf, GpuContext::new()?, identity, context, rows, Default::default())?;
    model.provision_slots(4)?;
    Ok(model)
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_joint_expert_sweep() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    check_expert_sweep(served_model(4096)?)
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_wide_joint_expert_sweep() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_with_rows(8192, 8192)?;
    model.bind_wide_solo()?;
    check_expert_sweep(model)
}

fn check_expert_sweep(mut model: Flash1017) -> Result<()> {
    use super::super::super::forward_support::POISON_SCRATCH;
    let ids: Vec<u32> = (1000..1000 + 4 * 2048).collect();
    let split = model.served.as_ref().unwrap().split;
    assert!(split > 0);
    let starts = [0usize, 17, 126, 383];
    let source = |lane: usize| &ids[lane * 2048..];
    let digest = |model: &mut Flash1017| -> Result<Vec<_>> {
        (0..4)
            .map(|i| {
                let mut d = Sha256::new();
                model.cache_at(i)?.write_image(&mut d)?;
                Ok(d.finalize())
            })
            .collect()
    };
    for i in 1..4 {
        model.serve_batch(&[(i, &source(i)[..starts[i]], &[], Some(0))])?;
    }
    let anchors = (0..4)
        .map(|i| model.cache_at(i)?.snapshot())
        .collect::<Result<Vec<_>>>()?;
    let base = digest(&mut model)?;
    let restore = |model: &mut Flash1017| -> Result<()> {
        for (i, a) in anchors.iter().enumerate() {
            model.cache_at(i)?.restore(a)?;
        }
        assert_eq!(digest(model)?, base);
        Ok(())
    };
    let request =
        |model: &mut Flash1017, permutation: usize, disable: bool, rev: bool| -> Result<_> {
            restore(model)?;
            joint::DISABLE_SWEEP.set(disable);
            joint::SWEPT.set(0);
            joint::CARRIED.set(0);
            let mut pos = starts;
            let mut ledger = Vec::new();
            let mut order = [2, 0, 3, 1];
            if rev {
                order.reverse();
            }
            for (rows, remaining) in [(512, 896), (512, 384), (384, 0), (1, 0)] {
                let req = order.map(|i| {
                    let start = pos[i];
                    pos[i] += rows;
                    (
                        i,
                        &source((i + permutation) % 4)[start..pos[i]],
                        &[] as &[ImageSpan],
                        Some(remaining),
                    )
                });
                if disable {
                    model.release_encode_scratch();
                }
                let outputs = model.serve_batch(&req).with_context(|| {
                    format!("shift={permutation} disable={disable} rows={rows} remaining={remaining}")
                })?;
                assert_eq!(outputs.len(), 4);
                let mut logits = [None; 4];
                for (i, output) in order.into_iter().zip(outputs) {
                    assert_eq!(model.cache_at(i)?.position(), pos[i]);
                    if remaining == 0 {
                        let output = output.context("missing replay logits")?;
                        let v = output.as_logical_slice::<f32>()?;
                        ensure!(v.len() >= 100000 && v.iter().all(|x| x.is_finite()));
                        logits[i] = Some(Sha256::digest(bytemuck::cast_slice(v)));
                    } else {
                        assert!(output.is_none());
                    }
                }
                ledger.push((digest(model)?, logits));
            }
            assert_eq!(joint::SWEPT.get(), if disable { 0 } else { 2 * split });
            assert_eq!(joint::CARRIED.get(), usize::from(!disable));
            assert!(model.encode_scratch.is_none());
            joint::DISABLE_SWEEP.set(false);
            Ok(ledger)
        };
    for shift in 0..4 {
        // The anchor rewinds rings, not append-only rows. Sweep first over
        // different bytes so the reference cannot supply a missing write.
        let previous = POISON_SCRATCH.replace(shift == 3);
        let a = request(&mut model, shift, false, shift % 2 == 0);
        POISON_SCRATCH.set(previous);
        let a = a?;
        let b = request(&mut model, shift, true, shift % 2 != 0)?;
        assert_eq!(a, b, "cache or logits drift at shift {shift}");
        if shift == 3 {
            let previous = POISON_SCRATCH.replace(true);
            let poisoned_control = request(&mut model, shift, true, false);
            POISON_SCRATCH.set(previous);
            assert_eq!(poisoned_control?, b, "hostile scratch changed the control");
        }
        let mut receipt = Sha256::new();
        for (images, logits) in &b {
            for hash in images.iter().chain(logits.iter().flatten()) {
                receipt.update(hash);
            }
        }
        eprintln!("CED control shift={shift} {:x}", receipt.finalize());
    }
    // Force the fourth lane to fail on device after a committed Encode
    // group. The cohort must be unusable until all four anchors rewind.
    let control = request(&mut model, 0, true, false)?;
    restore(&mut model)?;
    joint::SWEPT.set(0);
    for (offset, left) in [(0, 896), (512, 384)] {
        let req = [0, 1, 2, 3].map(|i| {
            let start = starts[i] + offset;
            (
                i,
                &source(i)[start..start + 512],
                &[] as &[ImageSpan],
                Some(left),
            )
        });
        joint::POISON_SWEEP.set(offset != 0);
        let result = model.serve_batch(&req);
        joint::POISON_SWEEP.set(false);
        if offset == 0 {
            assert!(result?.iter().all(Option::is_none));
        } else {
            let fault = result.err().context("poisoned sweep was published")?;
            assert!(model.encode_scratch.is_none());
            assert!(
                format!("{fault:#}")
                    .contains("invalid Flash-1017 cohort activation, route or attention"),
                "{fault:#}"
            );
        }
    }
    assert_eq!(joint::SWEPT.get(), 2 * split);
    for i in 0..4 {
        assert!(model.cache_at(i)?.snapshot().is_err());
    }
    assert_eq!(request(&mut model, 0, true, true)?, control);
    restore(&mut model)?;
    let mut bad = [u32::MAX; 512];
    bad[0] = ids[0];
    let mut req = [0, 1, 2, 3].map(|i| (i, &source(i)[..512], &[] as &[ImageSpan], Some(384)));
    req[3].1 = &bad;
    assert!(model.serve_batch(&req).is_err());
    assert_eq!(digest(&mut model)?, base);
    joint::SWEPT.set(0);
    model.serve_batch(&req[..3])?;
    assert_eq!(joint::SWEPT.get(), 0);
    assert_eq!(digest(&mut model)?[3], base[3]);
    restore(&mut model)?;
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_joint_encode_carry() -> Result<()> {
    use super::super::super::forward_support::POISON_SCRATCH;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(8192)?;
    let anchor = model.cache_at(2)?.snapshot()?;
    let ids: Vec<u32> = (1000..1000 + 4992).collect();
    let mut run = |fresh: bool| -> Result<_> {
        model.cache_at(2)?.restore(&anchor)?;
        joint::CARRIED.set(0);
        let mut peak = 0;
        let mut digest = Sha256::new();
        for (i, part) in ids.chunks(1536).enumerate() {
            if fresh {
                model.release_encode_scratch();
            }
            let remaining = ids.len() - i * 1536 - part.len();
            let mut out = model.serve_batch(&[(2, part, &[], Some(remaining))])?;
            model.cache_at(2)?.write_image(&mut digest)?;
            if remaining == 0 {
                assert!(model.encode_scratch.is_none());
                let logits = out.pop().flatten().context("missing replay logits")?;
                digest.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
            } else {
                assert!(out[0].is_none());
                let pool = &model.encode_scratch.as_ref().context("missing arena")?.pool;
                peak = peak.max(pool.free_bytes());
            }
        }
        assert_eq!(joint::CARRIED.get(), if fresh { 0 } else { 2 });
        assert!(peak > 0);
        Ok((digest.finalize(), peak))
    };
    let (control, peak) = run(true)?;
    let (reused, retained) = run(false)?;
    let previous = POISON_SCRATCH.replace(true);
    let poisoned = run(false);
    POISON_SCRATCH.set(previous);
    let (hostile, hostile_peak) = poisoned?;
    assert_eq!(control, reused);
    assert_eq!(control, hostile);
    assert!(retained <= peak && hostile_peak <= peak);
    eprintln!("joint encode bytes fresh={peak} reuse={retained} hostile={hostile_peak}");
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_whole_encode_router_fold() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = served_model(8192)?;
    let anchor = model.cache_at(1)?.snapshot()?;
    // Same 6144 rows in 12, 4 or 3 groups, then identical Replay.
    let ids: Vec<u32> = (1000..1000 + 6144 + 384).collect();
    let mut run = |width: usize| -> Result<_> {
        model.release_encode_scratch();
        model.cache_at(1)?.restore(&anchor)?;
        let mut peak = 0;
        let start = std::time::Instant::now();
        for (i, part) in ids[..6144].chunks_exact(width).enumerate() {
            let left = ids.len() - (i + 1) * width;
            let result = model.serve_batch(&[(1, part, &[], Some(left))])?;
            assert!(result[0].is_none());
            let pool = &model.encode_scratch.as_ref().context("missing pool")?.pool;
            peak = peak.max(pool.free_bytes());
        }
        let elapsed = start.elapsed().as_nanos();
        let mut digest = Sha256::new();
        model.cache_at(1)?.write_image(&mut digest)?;
        let mut replay = model.serve_batch(&[(1, &ids[6144..], &[], Some(0))])?;
        let logits = replay.pop().flatten().context("missing Replay logits")?;
        digest.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
        model.cache_at(1)?.write_image(&mut digest)?;
        eprintln!("ENCODE_FOLD {width} {elapsed} {peak}");
        Ok(digest.finalize())
    };
    let fixed = run(512)?;
    for pair in 0..5 {
        let mut widths = [1536, 2048];
        if pair % 2 != 0 {
            widths.reverse();
        }
        for width in widths {
            assert_eq!(run(width)?, fixed, "cache or logits drift at {width}");
        }
    }
    Ok(())
}
