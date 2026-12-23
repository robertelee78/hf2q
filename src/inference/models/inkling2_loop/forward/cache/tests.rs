use super::*;
use serde_json::json;
use std::{fs::File, io::Write, path::PathBuf};

mod glp;

fn root() -> Result<PathBuf> {
    Ok(std::env::var("HF2Q_INKLING_GRAPH")?.into())
}

fn equal(a: &Row, b: &Row) {
    for (left, right) in
        std::iter::once((&a.logits, &b.logits)).chain(a.captures.iter().zip(&b.captures))
    {
        assert_eq!(left.len(), right.len());
        assert_eq!(
            left.iter()
                .zip(right)
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None
        );
    }
}

fn fingerprint(t: &Target<'_>) -> Result<[u8; 32]> {
    Ok(t.checkpoint(usize::MAX)?.digest())
}

fn record(case: &str, row: Row) -> Result<Row> {
    let mut tape = proof::Tape::default();
    tape.add(case, "logits", &row.logits, safetensors::Dtype::F32);
    for (tap, values) in TAPS.iter().zip(&row.captures) {
        tape.add(
            case,
            &format!("capture/{tap}"),
            values,
            safetensors::Dtype::F32,
        );
    }
    tape.write(&root()?.join(format!("cache-{case}.safetensors")))?;
    Ok(row)
}

#[test]
#[ignore = "exclusive Metal, paired C2 projection and converted target"]
fn projected_tiles() -> Result<()> {
    use crate::inference::models::inkling2_loop::vision::{self, Batch, Image};
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let d = MlxDevice::new()?;
    let worker = Worker::new(&d);
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let (mut targets, mut tower) = Target::load_serving(&worker, &path, 2048, 1, 1, |_| Ok(None))?;
    let mut t = targets.pop().unwrap();
    let pixels: Vec<_> = (0..641 * 319 * 4).map(|i| i as u8).collect();
    let images = [Image {
        bytes: &pixels,
        width: 641,
        height: 319,
        channels: 4,
        grid: [1, 8, 17],
    }];
    let batch = Batch::admit(&images, 136, vision::serving_bytes(136))?;
    let projected = tower.forward(&batch)?.pop().unwrap();
    let rows = projected.as_slice::<f32>()?;
    let deadline = || Instant::now() + std::time::Duration::from_secs(120);
    for (start, n) in [(0, 128), (1021, 136), (1023, 8)] {
        let values = &rows[..n * WIDTH];
        seed(&mut t, start)?;
        for row in values.chunks_exact(WIDTH) {
            t.begin_image_row(row, false)?;
            assert!(matches!(
                t.resume_row(96, deadline())?.result,
                Poll::Ready(None)
            ));
        }
        let state = fingerprint(&t)?;
        let expected = t.token(crate::core::inkling_encoding::END)?;
        let after = fingerprint(&t)?;
        seed(&mut t, start)?;
        let before = fingerprint(&t)?;
        t.begin_image_prefill(values)?;
        assert!(t.resume_row(37, deadline())?.result.is_pending());
        t.cancel_row()?;
        assert_eq!(fingerprint(&t)?, before);
        let mut widths = Vec::new();
        while t.position() < start + n {
            let at = t.position();
            t.begin_image_prefill(&values[(at - start) * WIDTH..])?;
            loop {
                match t.resume_row(7, deadline())?.result {
                    Poll::Ready(None) => break,
                    Poll::Ready(Some(_)) => anyhow::bail!("head on image"),
                    Poll::Pending => assert_eq!(t.position(), at),
                }
            }
            widths.push(t.position() - at);
        }
        assert_eq!(fingerprint(&t)?, state);
        t.trim(start + n - 1)?;
        t.begin_image_prefill(&values[(n - 1) * WIDTH..])?;
        assert!(matches!(
            t.resume_row(96, deadline())?.result,
            Poll::Ready(None)
        ));
        assert_eq!(fingerprint(&t)?, state);
        let row = t.token(crate::core::inkling_encoding::END)?;
        equal(&expected, &row);
        assert_eq!(fingerprint(&t)?, after);
        eprintln!(
            "{}",
            json!({"start":start,"tiles":widths,"state":hex::encode(state),"logits":hex::encode(Sha256::digest(bytemuck::cast_slice::<f32,u8>(&row.logits)))})
        );
    }
    drop(projected);
    tower.settle()
}
fn schedules(t: &mut Target<'_>) -> Result<Row> {
    let ids = [1, 7, 2, 11, 3];
    let mode = if t.valid == VOCAB { "official" } else { "tiny" };
    let whole = record(&format!("{mode}-whole"), t.prefill(&ids)?)?;
    let hash = fingerprint(t)?;
    t.reset()?;
    t.prefill(&ids[..3])?;
    equal(
        &whole,
        &record(&format!("{mode}-split"), t.prefill(&ids[3..])?)?,
    );
    assert_eq!(fingerprint(t)?, hash);
    t.reset()?;
    for &id in &ids[..4] {
        t.token(id)?;
    }
    equal(
        &whole,
        &record(&format!("{mode}-serial"), t.token(ids[4])?)?,
    );
    assert_eq!(fingerprint(t)?, hash);
    Ok(whole)
}

#[test]
#[ignore = "reserved Metal worker, authenticated C2 and fresh HF2Q_INKLING_GRAPH"]
fn cooperative_schedule() -> Result<()> {
    use std::time::{Duration, Instant};
    let d = MlxDevice::new()?;
    let worker = Worker::new(&d);
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let mut lanes = Target::load_lanes(&worker, &path, 1026, 4)?;
    let mut out = File::create_new(root()?.join("cooperative.jsonl"))?;
    let mut controls = Vec::new();
    for (i, target) in lanes.iter_mut().enumerate() {
        let start = [0, 17, 1023, 1024][i];
        if start > 0 {
            seed(target, start)?;
        }
        let id = [1, 7, 2, 11][i];
        let row = record(&format!("control-{start}"), target.token(id)?)?;
        let hash = fingerprint(target)?;
        target.trim(start)?;
        let before = fingerprint(target)?;
        target.begin_row(id, true)?;
        assert!(target.resume_row(0, Instant::now()).is_err());
        let expired = target.resume_row(1, Instant::now())?;
        assert_eq!(expired.stages, 0);
        assert!(expired.result.is_pending());
        // Pause with an uncommitted attention output, just after a slot
        // write, at a pass boundary and immediately before the head.
        let cut = [1, 2, 60, 96][i];
        let end = Instant::now() + Duration::from_secs(60);
        let slice = target.resume_row(cut, end)?;
        assert_eq!(slice.stages, cut);
        assert!(slice.result.is_pending());
        assert!(target.checkpoint(usize::MAX).is_err());
        assert!(target.reset().is_err());
        assert!(target.token(id).is_err());
        assert_eq!(target.position(), start);
        target.cancel_row()?;
        assert_eq!(fingerprint(target)?, before);
        target.begin_row(id, true)?;
        controls.push((start, row, hash));
        writeln!(
            out,
            "{}",
            json!({"lane":i,"position":start,"cancelled_at_stage":cut,
            "rollback_sha256":hex::encode(before),"expected_sha256":hex::encode(hash)})
        )?;
    }
    let mut done = [false; 4];
    let mut stage = [0; 4];
    let limit = Instant::now() + Duration::from_secs(120);
    while !done.iter().all(|d| *d) {
        ensure!(Instant::now() < limit, "cooperative forward timeout");
        for i in [2, 0, 3, 1] {
            if done[i] {
                continue;
            }
            let (start, expected, hash) = &controls[i];
            let target = &mut lanes[i];
            let quantum = [1, 5, 17, 32][i];
            let slice = target.resume_row(quantum, limit)?;
            assert!((1..=quantum).contains(&slice.stages));
            stage[i] += slice.stages;
            if let Poll::Ready(result) = slice.result {
                let row = record(&format!("sliced-{start}"), result.context("missing head")?)?;
                equal(expected, &row);
                assert_eq!(stage[i], 97);
                assert_eq!(&fingerprint(target)?, hash);
                done[i] = true;
            }
            let n = *start + usize::from(done[i]);
            assert_eq!(target.position(), n);
            assert!(target.slots.iter().all(|s| s.cursor() == n));
            writeln!(
                out,
                "{}",
                json!({"lane":i,"quantum":quantum,"stages":slice.stages,
                "stage":stage[i],"committed":n,"head":done[i]})
            )?;
        }
    }
    // Rejoin all lanes after a solo decode quantum, then split again.
    // No lane may later submit a stale continuation over the packed visit.
    for (i, target) in lanes.iter_mut().enumerate() {
        target.trim(controls[i].0)?;
        target.begin_row([1, 7, 2, 11][i], true)?;
        assert_eq!(target.resume_row(24, limit)?.stages, 24);
    }
    let step = joint::resume(&mut lanes.iter_mut().collect::<Vec<_>>(), 2, Some(limit))?;
    assert!(step.rows.is_pending());
    assert_eq!(step.width.stages(), 2);
    for (target, (_, expected, hash)) in lanes.iter_mut().zip(&controls) {
        loop {
            ensure!(Instant::now() < limit, "rejoined forward timeout");
            if let Poll::Ready(row) = target.resume_row(24, limit)?.result {
                equal(expected, &row.context("missing rejoined head")?);
                assert_eq!(&fingerprint(target)?, hash);
                break;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "reserved Metal worker and B2 graph fixture"]
fn restore_rejects_corruption_before_mutation() -> Result<()> {
    let d = MlxDevice::new()?;
    let worker = Worker::new(&d);
    let mut t = proof::tiny(&worker, &root()?)?;
    let whole = schedules(&mut t)?;
    let full = fingerprint(&t)?;
    assert!(t.token(1).is_err());
    assert!(t.trim(usize::MAX).is_err());
    assert!(t.trim(3).is_err());
    t.trim(4)?;
    assert!(t.trim(3).is_err());
    let key = t.prefix_key();
    let n = elements(&t.slots, 4, false)? * 2 + size_of::<Checkpoint>();
    assert!(t.checkpoint(n - 1).is_err());
    let mut stored = t.checkpoint(n)?;
    assert!(t.checkpoint(usize::MAX).is_err());
    t.reset()?;
    assert!(t.prefill(&[]).is_err());
    assert!(t.prefill(&[1, 7, 59]).is_err());
    assert!(t.prefill(&[1; 6]).is_err());
    assert_eq!(t.position(), 0);
    t.token(11)?;
    assert!(t.restore(t.prefix_key(), &stored).is_err());
    stored.origin[2] ^= 1;
    assert!(t.restore(key, &stored).is_err());
    stored.origin[2] ^= 1;
    let short = MmapMut::map_anon(stored.data.len() - 2)?;
    let full_data = std::mem::replace(&mut stored.data, short);
    assert!(t.restore(key, &stored).is_err());
    stored.data = full_data;
    stored.data[17] ^= 1;
    assert!(t.restore(key, &stored).is_err());
    stored.data[17] ^= 1;
    stored.position = 6;
    assert!(t.restore(key, &stored).is_err());
    stored.position = 4;
    let mut cold = proof::tiny(&worker, &root()?)?;
    equal(&t.token(7)?, &cold.prefill(&[11, 7])?);
    t.restore(key, &stored)?;
    assert!(t.trim(3).is_err());
    drop(stored);
    cold.reset()?;
    let empty = cold.checkpoint(usize::MAX)?;
    let initial = cold.prefix_key();
    cold.token(1)?;
    cold.restore(initial, &empty)?;
    assert_eq!(cold.position(), 0);
    equal(&cold.prefill(&[1, 7, 2, 11, 3])?, &whole);
    equal(&t.token(3)?, &whole);
    assert_eq!(fingerprint(&t)?, full);
    t.slots.swap(6, 24);
    assert!(t.checkpoint(usize::MAX).is_err());
    t.slots.swap(6, 24);
    assert_eq!(fingerprint(&t)?, full);
    Ok(())
}

fn seed(t: &mut Target<'_>, position: usize) -> Result<()> {
    t.reset()?;
    for slot in &mut t.slots {
        slot.seed_boundary(position)?;
    }
    t.cursor = position;
    t.state.prefix = Sha256::new()
        .chain_update(t.state.origin)
        .chain_update(b"seeded boundary")
        .chain_update(position.to_le_bytes())
        .finalize()
        .into();
    Ok(())
}

fn verify_visits(t: &mut Target<'_>) -> Result<usize> {
    let mut changed = 0;
    for v in VisitPlan::reference().0 {
        let slot = &t.slots[v.cache_slot as usize];
        assert!(slot.matches(v, t.cursor));
        changed += slot.verify_write(&t.bank.layers[v.physical as usize], &mut t.ops)?;
    }
    Ok(changed)
}

// As in the PLE placement witness, queue completion and zero registrations
// can precede VM reclamation. Do not load again while the pages remain live.
fn reclaimed(
    d: &MlxDevice,
    baseline: admission::Sample,
    out: &mut File,
) -> Result<admission::Sample> {
    use std::time::{Duration, Instant};
    let start = Instant::now();
    let initial = admission::Sample::read(d)?;
    let mut sample = initial;
    let drained = |s: &admission::Sample| {
        s.process_footprint <= baseline.process_footprint + (256 << 20)
            && s.allocated <= baseline.allocated + (16 << 20)
    };
    while !drained(&sample) && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(10));
        sample = admission::Sample::read(d)?;
    }
    writeln!(
        out,
        "{}",
        json!({"stage":"reclamation","live":{"initial":initial,"settled":sample,
            "elapsed_ns":start.elapsed().as_nanos()},"drained":drained(&sample)})
    )?;
    ensure!(
        drained(&sample),
        "bank still resident after teardown: {sample:?}"
    );
    Ok(sample)
}

#[test]
#[ignore = "reserved Metal worker, authenticated C2 and fresh HF2Q_INKLING_GRAPH"]
fn authenticated_cohort() -> Result<()> {
    let d = MlxDevice::new()?;
    use mlx_native::{
        residency_allocation_count_for_test as roots,
        residency_commit_call_count_for_test as commits,
    };
    ensure!(
        d.residency_sets_enabled(),
        "release witness needs active residency"
    );
    assert_eq!(roots(), 0, "run on an isolated worker");
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let mut out = File::create_new(root()?.join("cache.jsonl"))?;
    let capacity = 16384;
    let worker = Worker::new(&d);
    let mut lanes = Target::load_lanes(&worker, &path, capacity, 4)?;
    let placed_roots = roots();
    assert!(placed_roots > 0);
    let pool = Rc::downgrade(&lanes[0].state.pool);
    let ledger = crate::serve::resident_memory::process();
    let baseline = lanes[0].admission().unwrap().before;
    let charge = lanes[0].admission().unwrap().plan.charge;
    let observe = |t: &Target<'_>| t.admission().unwrap().observe(admission::Sample::read(&d)?);
    writeln!(
        out,
        "{}",
        json!({"stage":"placement","source":lanes[0].identity(),"mode":Target::ARITHMETIC,"admission":lanes[0].admission(),"observed":observe(&lanes[0])?,"qualified":false})
    )?;
    let row = schedules(&mut lanes[0])?;
    writeln!(
        out,
        "{}",
        json!({"stage":"whole_chunk_serial","ids":[1,7,2,11,3],"logits_sha256":hex::encode(Sha256::digest(bytemuck::cast_slice::<f32,u8>(&row.logits))),"state_sha256":hex::encode(fingerprint(&lanes[0])?),"top1":row.greedy()})
    )?;
    let starts = [1023, 1024, 8191, 16383];
    for (t, pos) in lanes.iter_mut().zip(starts) {
        seed(t, pos)?;
    }
    let mut before = Vec::new();
    for t in &lanes {
        assert!(Rc::ptr_eq(&lanes[0].bank, &t.bank));
        before.push(fingerprint(t)?);
    }
    for i in 0..4 {
        let t = &mut lanes[i];
        let pos = starts[i];
        assert_eq!(before[i], fingerprint(t)?);
        let key = t.prefix_key();
        let image = t.checkpoint(usize::MAX)?;
        let row = record(&format!("{pos}-reference"), t.token(7)?)?;
        let changed = verify_visits(t)?;
        if pos == 16383 {
            assert!(changed > 0);
            assert!(t.token(1).is_err());
        }
        let after = fingerprint(t)?;
        let measured = observe(t)?;
        t.trim(pos)?;
        assert_eq!(fingerprint(t)?, before[i]);
        equal(&row, &record(&format!("{pos}-trim"), t.token(7)?)?);
        assert_eq!(fingerprint(t)?, after);
        if pos == 1023 {
            // Exercise split -> unsplit on the same physical slot.
            record("1024-before-rewind", t.token(2)?)?;
        }
        t.restore(key, &image)?;
        equal(&row, &record(&format!("{pos}-restore"), t.token(7)?)?);
        assert_eq!(fingerprint(t)?, after);
        writeln!(
            out,
            "{}",
            json!({"stage":"seeded_boundary","slot":i,"start":pos,"next":t.position(),"local_origin":t.position().saturating_sub(1024),"history_bytes":image.data.len(),"scaled_values":changed,"observed":measured,"before_sha256":hex::encode(before[i]),"after_sha256":hex::encode(after),"logits_sha256":hex::encode(Sha256::digest(bytemuck::cast_slice::<f32,u8>(&row.logits))),"top1":row.greedy()})
        )?;
    }
    // A real late error after all local rings have wrapped, not an injected
    // early return before the first command. The old undo must still work.
    let mut t = lanes.swap_remove(2);
    drop(lanes);
    let original = fingerprint(&t)?;
    let inputs = Rc::get_mut(&mut t.bank).unwrap().layers[19]
        .inputs
        .take()
        .unwrap();
    let failure = format!("{:#}", t.token(2).err().context("missing late failure")?);
    assert!(failure.contains("visit 43"), "{failure}");
    assert_eq!(t.position(), 8192);
    assert_eq!(fingerprint(&t)?, original);
    Rc::get_mut(&mut t.bank).unwrap().layers[19].inputs = Some(inputs);
    // A nonfinite FFN writer is detected only after the same submission
    // has already overwritten this visit's KV and raw history rings.

    let tap = swap_tap(&mut t, bf16::NAN)?;
    let writer_failure = format!(
        "{:#}",
        t.token(2).err().context("accepted nonfinite FFN writer")?
    );
    swap_tap(&mut t, tap)?;
    assert!(
        writer_failure.contains("visit 43")
            && writer_failure.contains("nonfinite Inkling output[0]"),
        "{writer_failure}"
    );
    assert_eq!(t.position(), 8192);
    assert_eq!(fingerprint(&t)?, original);
    t.trim(8191)?;
    assert_eq!(before[2], fingerprint(&t)?);
    t.token(7)?;
    assert_eq!(fingerprint(&t)?, original);
    record("8192-recovery", t.token(2)?)?;
    let changed = verify_visits(&mut t)?;
    let retained = t.checkpoint(usize::MAX)?;
    writeln!(
        out,
        "{}",
        json!({"stage":"recovered_submission","failure":failure,"writer_failure":writer_failure,"next":t.position(),"scaled_values":changed,"after_sha256":hex::encode(retained.digest()),"observed":observe(&t)?})
    )?;
    let previous_commits = commits();
    drop(t);
    assert!(pool.upgrade().is_some());
    assert_eq!(roots(), 0, "a model registration outlived its bank");
    assert!(commits() > previous_commits, "removals were not flushed");
    assert_eq!(ledger.total(), charge);
    drop(retained);
    assert!(pool.upgrade().is_none());
    assert_eq!(ledger.total(), 0);
    let released = reclaimed(&d, baseline, &mut out)?;
    writeln!(
        out,
        "{}",
        json!({"stage":"released","live":released,"baseline_bytes":baseline.allocated,"ledger":ledger.total(),
            "placed_registrations":placed_roots,"remaining_registrations":roots()})
    )?;
    // The recovery exercise above retires three lanes before the last
    // submission. Keep that reading separately: currentAllocatedSize
    // includes driver storage. Compare two identical four-lane retirements.
    let mut warm = None;
    for cycle in 1..=2 {
        let mut reloaded = Target::load_lanes(&worker, &path, capacity, 4)?;
        assert_eq!(roots(), placed_roots);
        assert_eq!(ledger.total(), charge);
        for lane in &mut reloaded {
            equal(&row, &lane.prefill(&[1, 7, 2, 11, 3])?);
            observe(lane)?;
        }
        let previous_commits = commits();
        drop(reloaded);
        let again = reclaimed(&d, baseline, &mut out)?;
        writeln!(
            out,
            "{}",
            json!({"stage":"released_again","cycle":cycle,"live":again,"baseline_bytes":warm,
                "ledger":ledger.total(),"remaining_registrations":roots()})
        )?;
        assert!(commits() > previous_commits);
        assert_eq!(roots(), 0);
        assert_eq!(ledger.total(), 0);
        if let Some(bytes) = warm {
            assert!(again.allocated <= bytes, "queue grew on reload: {again:?}");
        }
        warm = Some(again.allocated);
    }
    Ok(())
}

#[test]
#[ignore = "authenticated real-weight deadline, boundary and fault replay"]
fn joined_deadlines_and_faults() -> Result<()> {
    use std::time::{Duration, Instant};
    let d = MlxDevice::new()?;
    let worker = Worker::new(&d);
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let mut t = Target::load(&worker, &path, 1026)?;
    seed(&mut t, 1024)?;
    let original = fingerprint(&t)?;
    let mut report = File::create_new(root()?.join("joined.jsonl"))?;
    let end = Instant::now() + Duration::from_secs(90);
    let finish = |t: &mut Target<'_>, budget| -> Result<Row> {
        loop {
            let slice = t.resume_row(budget, end)?;
            assert!((1..=budget).contains(&slice.stages));
            if let Poll::Ready(result) = slice.result {
                return result.context("missing head");
            }
        }
    };
    t.begin_row(7, true)?;
    let reference = finish(&mut t, 1)?;
    let after = fingerprint(&t)?;
    t.trim(1024)?;
    assert_eq!(original, fingerprint(&t)?);
    let plan = VisitPlan::reference().0;
    for budget in [4, 5, 6, 7, 11, 12, 23, 24, 29, 47, 96] {
        t.begin_row(7, true)?;
        let expired = t.resume_row(budget, Instant::now())?;
        assert!(expired.result.is_pending() && expired.stages == 0);
        let slice = t.resume_row(budget, end)?;
        assert_eq!(slice.stages, budget);
        assert!(slice.result.is_pending());
        assert_eq!(t.position(), 1024);
        t.cancel_row()?;
        assert_eq!(original, fingerprint(&t)?);
        t.begin_row(7, true)?;
        equal(&reference, &finish(&mut t, budget)?);
        assert_eq!(after, fingerprint(&t)?);
        t.trim(1024)?;
        assert_eq!(original, fingerprint(&t)?);
        writeln!(
            report,
            "{}",
            json!({"budget":budget,"cancelled":hex::encode(original),"replayed":hex::encode(after)})
        )?;
    }
    // A pending solo window may be abandoned without cancelling the row.
    for windows in 1..=3 {
        t.begin_row(7, true)?;
        for _ in 0..windows {
            let slice = t.resume_row(24, end)?;
            assert!(slice.result.is_pending());
            assert_eq!(slice.stages, 24);
        }
        assert!(t.pending.as_ref().unwrap().prepared.is_some());
        assert_eq!(t.resume_row(24, Instant::now())?.stages, 0);
        let step = t.resume_row(1, end)?;
        assert_eq!(step.stages, 1);
        assert!(step.result.is_pending());
        equal(&reference, &finish(&mut t, 24)?);
        assert_eq!(after, fingerprint(&t)?);
        t.trim(1024)?;
        assert_eq!(original, fingerprint(&t)?);
    }
    // The first tail fails validation after the next command was encoded.
    // That command must not execute or survive the rollback.
    let restore = poison_projection(&mut t, 6, "attn_output.weight")?;
    t.begin_row(7, true)?;
    let failure = t
        .resume_row(24, end)
        .err()
        .context("invalid window published")?;
    restore(&mut t)?;
    assert!(format!("{failure:#}").contains("visit 6 physical 6"));
    assert_eq!(original, fingerprint(&t)?);
    t.begin_row(7, true)?;
    equal(&reference, &finish(&mut t, 24)?);
    assert_eq!(after, fingerprint(&t)?);
    t.trim(1024)?;
    t.begin_row(7, true)?;
    let mut p = t.pending.take().unwrap();
    assert_eq!(
        sequence::native::chain::run(&mut t, &mut p, 3, Some(Instant::now()), false)?,
        1
    );
    assert!(p.ffn.is_some());
    t.pending = Some(p);
    t.cancel_row()?;
    assert_eq!(original, fingerprint(&t)?);
    for mode in ["joined", "expire", "alternate", "chain_expire"] {
        t.begin_row(7, true)?;
        let mut expired = 0;
        for (j, v) in plan.iter().copied().enumerate() {
            let p = t.pending.as_ref().unwrap();
            assert_eq!(p.logical, j);
            if mode == "joined" || mode == "alternate" && j % 2 == 0 {
                let step = t.resume_row(2, end)?;
                assert_eq!(step.stages, 2);
                assert!(step.result.is_pending());
            } else {
                let mut p = t.pending.take().unwrap();
                if mode == "chain_expire" {
                    let count = (plan.len() - j).min(sequence::native::chain::VISITS);
                    let charged = sequence::native::chain::run(
                        &mut t,
                        &mut p,
                        count,
                        Some(Instant::now()),
                        false,
                    )?;
                    assert_eq!(charged, 1);
                    assert_eq!(p.logical, j);
                } else {
                    p.enter(v)?;
                    let w = &t.bank.layers[v.physical as usize];
                    let slot = &mut t.slots[v.cache_slot as usize];
                    slot.joined(
                        &mut t.ops,
                        w,
                        t.bank.depth.as_ref().unwrap(),
                        &mut p,
                        Some(Instant::now()),
                        &mut Trace::default(),
                    )?;
                }
                assert!(p.ffn.is_some());
                assert_eq!(p.blocks.len(), v.physical as usize / 6 + 1);
                t.pending = Some(p);
                let step = t.resume_row(1, end)?;
                assert_eq!(step.stages, 1);
                assert!(step.result.is_pending());
                expired += 1;
            }
            assert_eq!(t.position(), 1024);
        }
        equal(&reference, &finish(&mut t, 1)?);
        assert_eq!(after, fingerprint(&t)?);
        t.trim(1024)?;
        assert_eq!(original, fingerprint(&t)?);
        writeln!(
            report,
            "{}",
            json!({"mode":mode,"expired":expired,"cache":hex::encode(after),"logits":hex::encode(Sha256::digest(bytemuck::cast_slice::<f32,u8>(&reference.logits)))})
        )?;
    }
    for (physical, name, diagnostic) in [0usize, 6, 12, 18, 19]
        .map(|layer| {
            (
                layer,
                "attn_output.weight",
                "nonfinite Inkling attn_output.weight[0]",
            )
        })
        .into_iter()
        .chain([(0, "ffn_norm.weight", "nonfinite Inkling depth output")])
    {
        if physical == 6 {
            for logical in [18, 30] {
                t.begin_row(7, true)?;
                let first = t.resume_row(logical * 2, end)?;
                assert_eq!(first.stages, logical * 2);
                assert!(first.result.is_pending());
                let restore = poison_projection(&mut t, physical, name)?;
                let err = t
                    .resume_row(4, end)
                    .err()
                    .context("repeated NaN was not rejected in the same slice")?;
                restore(&mut t)?;
                let msg = format!("{err:#}");
                assert!(
                    msg.contains(diagnostic)
                        && msg.contains(&format!(
                            "visit {logical} physical {physical} slot {}",
                            plan[logical].cache_slot
                        )),
                    "{msg}"
                );
                assert_eq!(original, fingerprint(&t)?);
                writeln!(
                    report,
                    "{}",
                    json!({"repeated":logical,"error":msg,"restored":hex::encode(original)})
                )?;
            }
        }
        let restore = poison_projection(&mut t, physical, name)?;
        let error = format!(
            "{:#}",
            t.token(7)
                .err()
                .context("invalid attention was published")?
        );
        restore(&mut t)?;
        assert!(
            error.contains("joined")
                && error.contains(diagnostic)
                && error.contains(&format!("physical {physical} slot {physical}")),
            "{error}"
        );
        assert_eq!(t.position(), 1024);
        assert_eq!(original, fingerprint(&t)?);
        equal(&reference, &t.token(7)?);
        assert_eq!(after, fingerprint(&t)?);
        writeln!(
            report,
            "{}",
            json!({"layer":physical,"error":error,"restored":hex::encode(original),"retried":hex::encode(after)})
        )?;
        t.trim(1024)?;
    }
    Ok(())
}

// The output bank is immutable and has no dense copy. Swap in a mixed
// bank whose first literal row poisons exactly output column zero.
fn poison_projection(
    t: &mut Target<'_>,
    physical: usize,
    name: &'static str,
) -> Result<impl FnOnce(&mut Target<'_>) -> Result<()>> {
    enum Saved {
        Output(Box<state::PackedOutput>),
        Dense(bf16),
    }
    let saved = if name == "attn_output.weight" {
        let bad = state::PackedOutput::load(t.ops.device, |row, words| {
            words.fill(0x3800);
            if row == 0 {
                words[0] = bf16::NAN.to_bits();
            }
            Ok(())
        })?;
        let layer = &mut Rc::get_mut(&mut t.bank).unwrap().layers[physical];
        Saved::Output(layer.output.replace(Box::new(bad)).unwrap())
    } else {
        Saved::Dense(replace_dense(t, physical, name, bf16::NAN)?)
    };
    Ok(move |t: &mut Target<'_>| {
        match saved {
            Saved::Output(bank) => {
                Rc::get_mut(&mut t.bank).unwrap().layers[physical].output = Some(bank)
            }
            Saved::Dense(value) => {
                replace_dense(t, physical, name, value)?;
            }
        }
        Ok(())
    })
}

fn replace_dense(t: &mut Target<'_>, physical: usize, name: &str, value: bf16) -> Result<bf16> {
    let out = Rc::get_mut(&mut t.bank).unwrap().layers[physical]
        .dense
        .get_mut(name)
        .unwrap();
    Ok(std::mem::replace(
        &mut out.as_logical_mut_slice::<bf16>()?[0],
        value,
    ))
}

fn swap_tap(t: &mut Target<'_>, value: bf16) -> Result<bf16> {
    replace_dense(t, 19, "ffn_sconv.weight", value)
}

#[test]
#[ignore = "reserved Metal worker, authenticated C2 and fresh HF2Q_INKLING_GRAPH"]
fn prompt_tiles() -> Result<()> {
    use std::time::{Duration, Instant};
    let d = MlxDevice::new()?;
    let worker = Worker::new(&d);
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let mut t = Target::load(&worker, &path, 16384)?;
    let mut file = File::create_new(root()?.join("prompt-tiles.jsonl"))?;
    let deadline = || Instant::now() + Duration::from_secs(120);
    for (start, n) in [
        (0, 5),
        (1021, 6),
        (1024, 5),
        (1024, 128),
        (2046, 6),
        (8192, 7),
        (8192, 17),
        (0, 59),
        (0, 60),
        (0, 127),
        (896, 129),
        (0, 133),
    ] {
        let ids: Vec<_> = (0..n).map(|i| [1, 7, 2, 11, 3][i % 5]).collect();
        seed(&mut t, start)?;
        let expected = t.prefill(&ids)?;
        let end_hash = fingerprint(&t)?;
        t.trim(start + n - 1)?;
        let trimmed = fingerprint(&t)?;
        seed(&mut t, start)?;
        if start == 0 && n == 127 {
            let before = fingerprint(&t)?;
            // Poison the residual writer, not the projection or gate.
            let tap = replace_dense(&mut t, 19, "attn_sconv.weight", bf16::NAN)?;
            t.begin_prefill(&ids, true)?;
            let tile = t.tile.take().unwrap();
            let result = tile.resume(&mut t, 96, || true);
            replace_dense(&mut t, 19, "attn_sconv.weight", tap)?;
            let msg = format!(
                "{:#}",
                result.err().context("accepted nonfinite prompt residual")?
            );
            // Tap zero is the oldest: at cursor zero its first sample is row three.
            let site = format!("nonfinite Inkling residual[{}]", 3 * WIDTH);
            assert!(msg.contains("visit 43") && msg.contains(&site), "{msg}");
            assert_eq!(t.position(), start);
            assert_eq!(fingerprint(&t)?, before);
        }
        if n >= 127 {
            // A repeated physical layer now shares the validation flag with
            // its message gates. Fault only this visit after earlier writes.
            let before = fingerprint(&t)?;
            for (budget, finish_ffn) in [(1, true), (2, false), (2, true)] {
                t.begin_prefill(&ids, true)?;
                assert_eq!(t.resume_row(36, deadline())?.stages, 36);
                let restore = poison_projection(&mut t, 6, "attn_output.weight")?;
                let tile = t.tile.take().unwrap();
                let mut time = [true, finish_ffn].into_iter();
                let result = tile.resume(&mut t, budget, || time.next().unwrap_or(false));
                restore(&mut t)?;
                let error = result
                    .err()
                    .context("accepted nonfinite prompt projection")?;
                let msg = format!("{error:#}");
                assert!(
                    msg.contains("visit 18")
                        && msg.contains("nonfinite Inkling attn_output.weight[0]"),
                    "{msg}"
                );
                assert_eq!(t.position(), start);
                assert_eq!(fingerprint(&t)?, before);
            }
        }
        if start == 8192 {
            let before = fingerprint(&t)?;
            // Exhaust time after encoding attention with enough stage credits
            // for both halves. Resume the detached FFN and check every output.
            t.begin_prefill(&ids, true)?;
            let tile = t.tile.take().unwrap();
            let mut checks = [true, false].into_iter();
            let split = tile.resume(&mut t, 2, || checks.next().unwrap_or(false))?;
            assert_eq!(split.stages, 1);
            assert!(split.result.is_pending());
            assert_eq!(t.position(), start);
            let completed = t.resume_row(96, deadline())?;
            assert_eq!(completed.stages, 96);
            let Poll::Ready(Some(row)) = completed.result else {
                anyhow::bail!("split prompt did not finish")
            };
            equal(&expected, &row);
            assert_eq!(fingerprint(&t)?, end_hash);
            seed(&mut t, start)?;
            t.begin_prefill(&ids, true)?;
            assert!(t.resume_row(0, deadline()).is_err());
            let pending = t.resume_row(96, deadline())?;
            assert_eq!(pending.stages, 96);
            assert!(pending.result.is_pending());
            assert_eq!(t.position(), start);
            t.cancel_row()?;
            assert_eq!(fingerprint(&t)?, before);
            let tap = swap_tap(&mut t, bf16::NAN)?;
            t.begin_prefill(&ids, true)?;
            let failure = t
                .resume_row(97, deadline())
                .err()
                .context("accepted nonfinite tile writer")?;
            swap_tap(&mut t, tap)?;
            let failure = format!("{failure:#}");
            assert!(
                failure.contains("visit 43") && failure.contains("nonfinite Inkling output[0]"),
                "{failure}"
            );
            assert_eq!(fingerprint(&t)?, before);
            writeln!(
                file,
                "{}",
                json!({"start":start,"failure":failure,"restored":hex::encode(before)})
            )?;
        }
        let mut spans = Vec::new();
        let row = loop {
            let at = t.position();
            t.begin_prefill(&ids[at - start..], true)?;
            let result = loop {
                let slice = t.resume_row(7, deadline())?;
                if let Poll::Ready(row) = slice.result {
                    break row;
                }
                assert_eq!(t.position(), at);
                assert!(slice.stages > 0);
            };
            spans.push(t.position() - at);
            if let Some(row) = result {
                break row;
            }
            assert!(t.position() < start + n);
        };
        if start == 1024 && n == 128 || start == 8192 {
            assert_eq!(spans, [n]);
        }
        let row = record(&format!("prompt-{start}-{n}"), row)?;
        equal(&expected, &row);
        assert_eq!(t.position(), start + n);
        assert_eq!(fingerprint(&t)?, end_hash);
        t.trim(start + n - 1)?;
        assert_eq!(fingerprint(&t)?, trimmed);
        equal(&row, &t.token(ids[n - 1])?);
        assert_eq!(fingerprint(&t)?, end_hash);
        writeln!(
            file,
            "{}",
            json!({"start":start,"rows":n,"spans":spans,"logits":hex::encode(Sha256::digest(bytemuck::cast_slice::<f32,u8>(&row.logits))),"state":hex::encode(end_hash),"trim":hex::encode(trimmed)})
        )?;
    }
    Ok(())
}
