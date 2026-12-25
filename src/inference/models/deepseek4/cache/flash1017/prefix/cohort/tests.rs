use std::{fs, path::PathBuf};

use super::super::{GgufFile, GpuContext, ThinkingMode};
use super::*;
use crate::core::split_artifact::resolve_split_bundle;

fn row_bits(logits: &MlxBuffer) -> Result<[u32; 64]> {
    let row: [f32; 64] = logits.as_slice::<f32>()?.try_into()?;
    assert!(row.iter().all(|v| v.is_finite()));
    Ok(row.map(f32::to_bits))
}

#[test]
fn greedy_replay_keeps_the_cooperative_ced_boundary_as_neighbours_finish() {
    // A 4,432-token bootstrap reserves the final ID for recovery. Merging
    // the 335-row tail into the second chunk changes which rows are replayed.
    for budgets in [[2048; 3], [8192; 3], [2048, 4095, 8192]] {
        let mut cursor = 0;
        for (available, end) in budgets.into_iter().zip([2048, 4096, 4431]) {
            let span = prompt_range(cursor, 4431, available, Some(8192 / 4));
            assert_eq!(span, cursor..end);
            cursor = span.end;
        }
    }
    assert_eq!(prompt_range(2048, 4431, 8192, Some(8192)), 2048..4431);
    assert_eq!(prompt_range(2048, 4431, 8192, None), 2048..4431);
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_prefill_recovers_across_changing_neighbours() -> Result<()> {
    use sha2::{Digest, Sha256};
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let path = PathBuf::from(std::env::var_os("MODEL").context("set MODEL")?);
    let bundle = resolve_split_bundle(&path)?.context("missing C9a publication")?;
    let (mut session, _) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        GpuContext::new()?,
        8192,
        2048,
        super::super::Execution::Served,
        Default::default(),
        None,
    )?;
    session.reserve_slots(4)?;
    let mut cohort = Cohort::new(session)?;
    // This test compares schedules from fixed starts.
    for slot in 0..4 {
        cohort.model.cache_at(slot)?.keep_points(0, 0);
    }
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    // Two prefills, then one neighbour decoding, then just one long
    // prompt. Replay and Last are unchanged when the neighbour leaves.
    let a: Vec<u32> = (1000..1000 + 5505).collect();
    let b: Vec<u32> = (9000..9000 + 1409).collect();
    let checksum = |v: &MlxBuffer| -> Result<_> {
        let logits = v.as_logical_slice::<f32>()?;
        ensure!(logits.iter().all(|x| x.is_finite()));
        Ok(Sha256::digest(bytemuck::cast_slice(logits)))
    };
    let run = |cohort: &mut Cohort, borrow: bool| -> Result<_> {
        cohort.reset(0)?;
        cohort.reset(1)?;
        let mut x = cohort.begin(0, &a, &chat, &Default::default())?;
        let mut y = cohort.begin(1, &b, &chat, &Default::default())?;
        let third = cohort.begin(2, &a, &chat, &Default::default())?;
        for three in [[&x, &y, &third], [&third, &x, &y], [&y, &third, &x]] {
            assert!(cohort.encode_group(three.into_iter().map(Some)).is_none());
        }
        cohort.reset(2)?;
        let mut widths = Vec::new();
        let mut logits = [Vec::new(), Vec::new()];
        let mut decoded = false;
        while x.cursor != a.len() {
            let joint = y.cursor != b.len();
            let mixed = !joint && !decoded;
            let offer = if joint {
                1024
            } else if mixed {
                2047
            } else {
                2048
            };
            let group = if !borrow {
                None
            } else if joint {
                cohort.encode_group([Some(&x), Some(&y)].into_iter())
            } else if mixed {
                cohort.encode_group([Some(&x), None].into_iter())
            } else {
                cohort.encode_group([Some(&x)].into_iter())
            };
            let span = x.next(offer, group);
            widths.push(span.len());
            let mut lanes = vec![(
                0,
                &a[span.clone()],
                &[] as &[ImageSpan],
                Some(x.remaining_after(span.len())),
            )];
            if joint {
                let next = y.next(2048 - span.len(), group);
                lanes.push((
                    1,
                    &b[next.clone()],
                    &[],
                    Some(y.remaining_after(next.len())),
                ));
            } else if mixed {
                lanes.push((1, &[201], &[], None));
                decoded = true;
            }
            for (index, result) in cohort.forward_vision(&lanes)?.iter().enumerate() {
                if let Some(output) = result {
                    logits[index].push(checksum(output)?);
                }
            }
            cohort.advance(0, &mut x)?;
            if joint {
                cohort.advance(1, &mut y)?;
            }
        }
        assert!(decoded);
        if borrow {
            assert_eq!(widths, [1024, 512, 512, 512, 2048, 512, 384, 1]);
        }
        assert_eq!(logits[0].len(), 2);
        assert_eq!(logits[1].len(), 3);
        let mut state = Sha256::new();
        for i in 0..2 {
            cohort.model.cache_at(i)?.write_image(&mut state)?;
        }
        let mut retry = cohort.begin(0, &a, &chat, &Default::default())?;
        assert_eq!(
            (retry.source, retry.cached_tokens),
            (PrefixSource::Recovery, a.len() - 1)
        );
        let last = retry.next(2048, cohort.encode_group([Some(&retry)].into_iter()));
        let out = cohort.forward_vision(&[(0, &a[last], &[], Some(0))])?;
        assert!(cohort.advance(0, &mut retry)?);
        assert_eq!(
            checksum(out[0].as_ref().context("retry logits")?)?,
            logits[0][1]
        );
        Ok((state.finalize(), logits))
    };
    assert_eq!(run(&mut cohort, true)?, run(&mut cohort, false)?);

    // Reproduce the near-1M suffix geometry with just the last two chunks:
    // Replay 512, Last 255, final ID. The chat suffix replaces two IDs.
    cohort.reset(0)?;
    let mut prompt = cohort.begin(0, &a[..768], &chat, &Default::default())?;
    for span in [0..512, 512..767, 767..768] {
        let remaining = prompt.remaining_after(span.len());
        cohort.forward_vision(&[(0, &a[span], &[], Some(remaining))])?;
        cohort.advance(0, &mut prompt)?;
    }
    let mut edited = a[..1280].to_vec();
    edited[766] = 42;
    assert_eq!(cohort.best_slot(&[3, 0], &edited, &chat, &Default::default())?, 0);
    let resumed = cohort.begin(0, &edited, &chat, &Default::default())?;
    assert_eq!(
        (resumed.source, resumed.cached_tokens),
        (PrefixSource::EncoderCut, 766)
    );
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn trained_wide_solo_resumes_after_join_and_cancellation() -> Result<()> {
    use sha2::{Digest, Sha256};
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let path = PathBuf::from(std::env::var_os("MODEL").context("set MODEL")?);
    let bundle = resolve_split_bundle(&path)?.context("missing C9a publication")?;
    let (mut session, _) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        GpuContext::new()?,
        32768,
        8192,
        super::super::Execution::Served,
        Default::default(),
        None,
    )?;
    session.reserve_slots(4)?;
    session.bind_wide_solo()?;
    let mut cohort = Cohort::new(session)?;
    // This test compares schedules from fixed starts.
    for slot in 0..4 {
        cohort.model.cache_at(slot)?.keep_points(0, 0);
    }
    assert_eq!((cohort.max_rows(), cohort.lane_rows()), (2048, 512));
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    let ids: Vec<u32> = (1000..1000 + 17 + 2 * 8192 + 4096 + 384 + 1).collect();
    let mut run = |wide: bool| -> Result<_> {
        cohort.reset(3)?;
        let mut seed = cohort.begin(3, &ids[..17], &chat, &Default::default())?;
        for span in [0..16, 16..17] {
            let left = seed.remaining_after(span.len());
            cohort.forward_vision(&[(3, &ids[span], &[], Some(left))])?;
            cohort.advance(3, &mut seed)?;
        }
        let mut pending = cohort.begin(3, &ids, &chat, &Default::default())?;
        assert_eq!(pending.cached_tokens, 17);
        if wide {
            let part = &ids[17..17 + 8192];
            let remaining = pending.remaining_after(part.len());
            let lane = (3, part, &[] as &[ImageSpan], Some(remaining));
            assert!(cohort
                .forward_vision(&[lane, (0, &ids[..1], &[], None)])
                .is_err());
            for left in [None, Some(383)] {
                assert!(cohort.forward_vision(&[(3, part, &[], left)]).is_err());
            }
            cohort.encode_solo(3, part, &ids[17 + 8192..ids.len() - 1], None)?;
            assert!(!cohort.advance(3, &mut pending)?);
            let other = cohort.begin(1, &ids, &chat, &Default::default())?;
            assert_eq!(
                cohort.encode_group([Some(&pending), Some(&other)].into_iter()),
                Some(1024)
            );
            assert_eq!(
                cohort.encode_group([Some(&pending), None].into_iter()),
                None
            );
            cohort.reset(1)?;
            // Supersede the incomplete append. Its wide rows are not a turn.
            let mut cancelled = pending;
            pending = cohort.begin(3, &ids, &chat, &Default::default())?;
            assert_eq!(
                (pending.source, pending.cached_tokens),
                (PrefixSource::Prompt, 17)
            );
            assert!(cohort.advance(3, &mut cancelled).is_err());
        }
        let mut receipt = Sha256::new();
        let mut widths = Vec::new();
        loop {
            let group = if wide {
                cohort.encode_group([Some(&pending)].into_iter())
            } else {
                None
            };
            let span = pending.next(group.unwrap_or(512), group);
            let left = pending.remaining_after(span.len());
            let part = &ids[span.clone()];
            widths.push(part.len());
            let out = if group.is_some() && left > 0 {
                cohort.encode_solo(3, part, &ids[span.end..span.end + left], None)?
            } else {
                cohort.forward_vision(&[(3, part, &[], Some(left))])?
            };
            // Match both control arms immediately before the terminal group,
            // at the recovery cut, and after the final prompt ID.
            if left == 4096 + 384 || left == 0 {
                cohort.model.cache_at(3)?.write_image(&mut receipt)?;
            }
            if left == 0 {
                let logits = out[0].as_ref().context("missing Replay/Last logits")?;
                receipt.update(bytemuck::cast_slice(logits.as_logical_slice::<f32>()?));
            } else {
                assert!(out[0].is_none());
            }
            if cohort.advance(3, &mut pending)? {
                break;
            }
        }
        if wide {
            assert_eq!(widths, [8192, 8192, 4480, 1]);
        }
        Ok(receipt.finalize())
    };
    assert_eq!(run(true)?, run(false)?);
    Ok(())
}

#[test]
#[ignore = "requires Metal and converted B3 main; run scripts/adr066_replay/main.py prepare first"]
fn converted_cohort_prefix_resume_and_controls() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_G4_REPLAY").context("set HF2Q_G4_REPLAY")?);
    let bundle =
        resolve_split_bundle(&root.join("model.hf2q.json"))?.context("missing B3 publication")?;
    let ids: [u32; 8] = serde_json::from_slice(&fs::read(root.join("tokens.json"))?)?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let (mut session, _) = PrefixSession::load(
        gguf,
        GpuContext::new()?,
        16,
        8,
        super::super::Execution::Diagnostic { flash: false },
        Default::default(),
        None,
    )?;
    session.reserve_slots(2)?;
    let mut cohort = Cohort::new(session)?;
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    let thinking = EncodeOptions::new(ThinkingMode::Thinking);

    // Distinct recovery boundaries in the same submission, in reverse order.
    let mut a = cohort.begin(0, &ids, &chat, &Default::default())?;
    let mut b = cohort.begin(1, &ids[..7], &chat, &Default::default())?;
    let budget = cohort.max_rows();
    assert_eq!(a.next(budget, None), 0..4);
    assert_eq!(b.next(budget, None), 0..3);
    for complete in [false, true] {
        cohort.forward(&[
            (1, &ids[b.next(budget, None)]),
            (0, &ids[a.next(budget, None)]),
        ])?;
        assert_eq!(cohort.advance(0, &mut a)?, complete);
        assert_eq!(cohort.advance(1, &mut b)?, complete);
    }
    cohort.forward(&[(0, &[0])])?;

    // A rewritten decode permits prompt reuse; an exact retry needs logits
    // and instead prefers the shorter live slot. Probes must not rewind it
    // or discard the other slot's prompt in favor of its recovery point.
    let mut rewritten = ids.to_vec();
    rewritten.push(1);
    let mut edited = ids;
    edited[5] ^= 1;
    assert_eq!(cohort.best_slot(&[1, 0], &edited, &chat, &Default::default())?, 0);
    assert_eq!(cohort.best_slot(&[1, 0], &rewritten, &chat, &Default::default())?, 0);
    assert_eq!(cohort.best_slot(&[0, 1], &ids, &chat, &Default::default())?, 1);
    assert!(cohort.begin(0, &[u32::MAX], &chat, &Default::default()).is_err());
    let mut prompt = cohort.begin(0, &rewritten, &chat, &Default::default())?;
    let mut live = cohort.begin(1, &ids, &chat, &Default::default())?;
    assert_eq!(
        (prompt.source, prompt.cached_tokens),
        (PrefixSource::Prompt, 8)
    );
    assert_eq!((live.source, live.cached_tokens), (PrefixSource::Live, 7));
    let rows = cohort.forward(&[
        (0, &rewritten[prompt.next(budget, None)]),
        (1, &ids[live.next(budget, None)]),
    ])?;
    let expected = row_bits(&rows[1])?;
    assert!(cohort.advance(0, &mut prompt)?);
    assert!(cohort.advance(1, &mut live)?);

    // A one-token continuation needs its recovery snapshot at begin, before
    // that token overwrites the live state. Replaying it must be bitwise exact.
    let mut retry = cohort.begin(1, &ids, &chat, &Default::default())?;
    assert_eq!(
        (retry.source, retry.cached_tokens),
        (PrefixSource::Recovery, 7)
    );
    let replay = cohort.forward(&[(1, &ids[retry.next(budget, None)])])?;
    assert_eq!(row_bits(&replay[0])?, expected);
    assert!(cohort.advance(1, &mut retry)?);

    // Change only controls, cancel at the recovery split, then reuse the same
    // physical lane. Even at a matching cursor the cancelled turn cannot win.
    let mut cancelled = cohort.begin(0, &rewritten, &thinking, &Default::default())?;
    assert_eq!(cancelled.source, PrefixSource::Cold);
    cohort.forward(&[(0, &rewritten[cancelled.next(budget, None)])])?;
    assert!(!cohort.advance(0, &mut cancelled)?);
    cohort.reset(0)?;
    let mut fresh = cohort.begin(0, &rewritten, &thinking, &Default::default())?;
    assert_eq!((fresh.source, fresh.cached_tokens), (PrefixSource::Cold, 0));
    for range in [0..2, 2..5] {
        assert_eq!(fresh.next(range.len(), None), range);
        cohort.forward(&[(0, &rewritten[range])])?;
        assert!(!cohort.advance(0, &mut fresh)?);
    }
    cohort.forward(&[(0, &rewritten[fresh.next(budget, None)])])?;
    assert!(cohort.advance(0, &mut cancelled).is_err());
    assert!(cohort.advance(0, &mut fresh)?);
    rewritten.push(2);
    assert_eq!(cohort.best_slot(&[0, 1], &rewritten, &chat, &Default::default())?, 1);
    assert_eq!(cohort.best_slot(&[1, 0], &rewritten, &thinking, &Default::default())?, 0);

    // The worker drops Pending on disconnect. Its completed GPU transaction
    // is not a usable hit, even if the retry has exactly the same suffix.
    let mut continuation = ids.to_vec();
    continuation.extend_from_slice(&ids[..6]);
    let mut partial = cohort.begin(1, &continuation, &chat, &Default::default())?;
    assert_eq!(partial.cached_tokens, ids.len());
    cohort.forward(&[(1, &continuation[partial.next(budget, None)])])?;
    assert!(!cohort.advance(1, &mut partial)?);
    drop(partial);
    let mut resumed = cohort.begin(1, &continuation, &chat, &Default::default())?;
    assert_eq!(
        (resumed.source, resumed.cached_tokens),
        (PrefixSource::Prompt, ids.len())
    );
    assert_eq!(cohort.committed_tokens(1)?, &ids);
    for done in [false, true] {
        cohort.forward(&[(1, &continuation[resumed.next(budget, None)])])?;
        assert_eq!(cohort.advance(1, &mut resumed)?, done);
    }
    assert_eq!(cohort.committed_tokens(1)?, continuation);
    Ok(())
}
