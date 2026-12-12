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
#[ignore = "requires Metal and converted B3 main; run scripts/adr066_replay/main.py prepare first"]
fn converted_cohort_prefix_resume_and_controls() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_G4_REPLAY").context("set HF2Q_G4_REPLAY")?);
    let bundle =
        resolve_split_bundle(&root.join("model.hf2q.json"))?.context("missing B3 publication")?;
    let ids: [u32; 8] = serde_json::from_slice(&fs::read(root.join("tokens.json"))?)?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let mut session = PrefixSession::load(gguf, GpuContext::new()?, 16, 8, false)?;
    session.reserve_slots(2)?;
    let mut cohort = Cohort::new(session)?;
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    let thinking = EncodeOptions::new(ThinkingMode::Thinking);

    // Distinct recovery boundaries in the same submission, in reverse order.
    let mut a = cohort.begin(0, &ids, &chat, None)?;
    let mut b = cohort.begin(1, &ids[..7], &chat, None)?;
    let budget = cohort.max_rows();
    assert_eq!(a.next(budget), 0..4);
    assert_eq!(b.next(budget), 0..3);
    for complete in [false, true] {
        cohort.forward(&[(1, &ids[b.next(budget)]), (0, &ids[a.next(budget)])])?;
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
    assert_eq!(cohort.best_slot(&[1, 0], &edited, &chat, None)?, 0);
    assert_eq!(cohort.best_slot(&[1, 0], &rewritten, &chat, None)?, 0);
    assert_eq!(cohort.best_slot(&[0, 1], &ids, &chat, None)?, 1);
    assert!(cohort.begin(0, &[u32::MAX], &chat, None).is_err());
    let mut prompt = cohort.begin(0, &rewritten, &chat, None)?;
    let mut live = cohort.begin(1, &ids, &chat, None)?;
    assert_eq!(
        (prompt.source, prompt.cached_tokens),
        (PrefixSource::Prompt, 8)
    );
    assert_eq!((live.source, live.cached_tokens), (PrefixSource::Live, 7));
    let rows = cohort.forward(&[
        (0, &rewritten[prompt.next(budget)]),
        (1, &ids[live.next(budget)]),
    ])?;
    let expected = row_bits(&rows[1])?;
    assert!(cohort.advance(0, &mut prompt)?);
    assert!(cohort.advance(1, &mut live)?);

    // A one-token continuation needs its recovery snapshot at begin, before
    // that token overwrites the live state. Replaying it must be bitwise exact.
    let mut retry = cohort.begin(1, &ids, &chat, None)?;
    assert_eq!(
        (retry.source, retry.cached_tokens),
        (PrefixSource::Recovery, 7)
    );
    let replay = cohort.forward(&[(1, &ids[retry.next(budget)])])?;
    assert_eq!(row_bits(&replay[0])?, expected);
    assert!(cohort.advance(1, &mut retry)?);

    // Change only controls, cancel at the recovery split, then reuse the same
    // physical lane. Even at a matching cursor the cancelled turn cannot win.
    let mut cancelled = cohort.begin(0, &rewritten, &thinking, None)?;
    assert_eq!(cancelled.source, PrefixSource::Cold);
    cohort.forward(&[(0, &rewritten[cancelled.next(budget)])])?;
    assert!(!cohort.advance(0, &mut cancelled)?);
    cohort.reset(0)?;
    let mut fresh = cohort.begin(0, &rewritten, &thinking, None)?;
    assert_eq!((fresh.source, fresh.cached_tokens), (PrefixSource::Cold, 0));
    for range in [0..2, 2..5] {
        assert_eq!(fresh.next(range.len()), range);
        cohort.forward(&[(0, &rewritten[range])])?;
        assert!(!cohort.advance(0, &mut fresh)?);
    }
    cohort.forward(&[(0, &rewritten[fresh.next(budget)])])?;
    assert!(cohort.advance(0, &mut cancelled).is_err());
    assert!(cohort.advance(0, &mut fresh)?);
    rewritten.push(2);
    assert_eq!(cohort.best_slot(&[0, 1], &rewritten, &chat, None)?, 1);
    assert_eq!(cohort.best_slot(&[1, 0], &rewritten, &thinking, None)?, 0);
    Ok(())
}
