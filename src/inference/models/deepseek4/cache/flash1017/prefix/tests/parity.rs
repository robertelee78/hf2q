//! Verification must see the single-token target distribution for every
//! proposal, including proposals that will be discarded. A retained prefix
//! must also leave the same cache (including DSpark) as sequential decode.
use super::*;
use crate::core::split_artifact::{resolve_split_bundle, SplitCompanionRole};
use sha2::Sha256;

fn digest(model: &mut Flash1017) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    model.cache().write_image(&mut h)?;
    Ok(h.finalize().into())
}

#[test]
#[ignore = "requires trained bundle and reserved Metal host"]
fn served_verify_rows_and_all_retained_prefixes() -> Result<()> {
    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing Flash-1017")?;
    let meta = bundle.manifest();
    let side = meta
        .companions
        .iter()
        .find(|c| c.role == SplitCompanionRole::DsparkDrafter)
        .context("missing DSpark")?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let companion = GgufFile::open(&bundle.generation_dir().join(&side.file.name))?;
    let ctx = GpuContext::new()?;
    let eligible = ctx.device().name() == "Apple M5 Ultra"
        && crate::inference::models::deepseek4::submission::retained_reference_pipeline_enabled();
    let (mut session, draft) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        ctx,
        2048,
        1024,
        Execution::Served,
        Some(meta.text.identity_sha256.as_str()),
        Default::default(),
        Some((&companion, &side.file.sha256)),
    )?;
    let draft = draft.context("missing bound draft")?;
    let opts = EncodeOptions::new(ThinkingMode::Chat);
    let prefill = |s: &mut PrefixSession, ids: &[u32]| {
        s.prefill_with(ids, &opts, None, None, |model, chunk, left, scratch| {
            model.prompt_chunk(chunk, &[], left, Some(&draft), scratch)
        })
    };

    // Cross a window wrap and a compression boundary inside the block.
    let mut prompt = vec![0, 128799];
    prompt.extend(
        [3476, 477, 277, 5801, 734, 26084]
            .into_iter()
            .cycle()
            .take(509),
    );
    prefill(&mut session, &prompt)?;
    let m = &mut session.model;
    let start = m.cache().snapshot()?;
    let proposals = [989, 20811, 28, 73615, 20255, 14];
    let before = digest(m)?;
    draft.predict(m, proposals[0], None)?;
    assert_eq!(digest(m)?, before);
    let err = m
        .verify_block(&proposals[1..], true, Some(&draft))
        .err()
        .context("stale seed")?;
    assert!(err.to_string().contains("Engram verification seed mismatch"));
    m.cache().restore(&start)?;
    assert_eq!(digest(m)?, before);
    let mut serial = Vec::new();
    for id in proposals {
        let (y, taps, _) = m.verify_block(&[id], false, None)?;
        draft.capture(m, &taps, 0..1)?;
        let logits = y.as_logical_slice::<f32>()?;
        assert!(logits.iter().all(|v| v.is_finite()));
        serial.push((logits.to_vec(), digest(m)?));
    }
    let vocab = serial[0].0.len();
    for (width, predicted) in (2..=proposals.len())
        .map(|n| (n, false))
        .chain((1..=proposals.len()).map(|n| (n, true)))
    {
        for keep in 1..=width {
            m.cache().restore(&start)?;
            if predicted {
                draft.predict(m, proposals[0], None)?;
            }
            let (y, taps, pools) = m.verify_block(&proposals[..width], predicted, Some(&draft))?;
            let logits = y.as_logical_slice::<f32>()?;
            assert_eq!(logits.len(), width * vocab);
            for (i, row) in logits.chunks_exact(vocab).enumerate() {
                let expected = &serial[i].0;
                if let Some(col) = row
                    .iter()
                    .zip(expected)
                    .position(|(x, y)| x.to_bits() != y.to_bits())
                {
                    panic!(
                        "width {width} row {i} col {col}: {} != {}",
                        row[col], expected[col]
                    );
                }
            }
            if keep < width {
                m.cache().retain_verified(&start, keep, pools)?;
            }
            draft.capture(m, &taps, 0..keep)?;
            assert_eq!(digest(m)?, serial[keep - 1].1, "width {width} keep {keep}");
        }
    }
    m.cache().restore(&start)?;
    let next = |model: &mut Flash1017| -> Result<[u8; 32]> {
        let block = draft.propose(model, 1002)?;
        let mut hash = Sha256::new();
        hash.update(bytemuck::cast_slice(block.ids.as_logical_slice::<i32>()?));
        hash.update(bytemuck::cast_slice(
            block.confidence.as_logical_slice::<f32>()?,
        ));
        Ok(hash.finalize().into())
    };
    for pos in 507..=511 {
        prefill(&mut session, &prompt[..pos])?;
        let m = &mut session.model;
        assert_eq!(m.cache().position(), pos);
        let anchor = m.cache().snapshot()?;
        let initial = digest(m)?;
        let mut expected = Vec::new();
        for token in proposals {
            let (_, taps, _) = m.verify_block(&[token], false, None)?;
            draft.capture(m, &taps, 0..1)?;
            expected.push((digest(m)?, next(m)?));
        }
        for width in 1..=6 {
            for keep in 1..=width {
                for (predicted, reject) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    if reject && !eligible {
                        continue;
                    }
                    m.cache().restore(&anchor)?;
                    if predicted {
                        draft.predict(m, proposals[0], None)?;
                    }
                    let (_, mut taps, pools) =
                        m.verify_block(&proposals[..width], predicted, Some(&draft))?;
                    taps.verify_private(eligible, reject)?;
                    if keep < width {
                        m.cache().retain_verified(&anchor, keep, pools)?;
                    }
                    draft.capture(m, &taps, 0..keep)?;
                    assert_eq!((digest(m)?, next(m)?), expected[keep - 1],
                               "position {pos} width {width} keep {keep} invalid {reject} seeded {predicted}");
                }
            }
            // Drop a completed, unpublished tail, as on draw cancellation.
            m.cache().restore(&anchor)?;
            let (_, taps, _) = m.verify_block(&proposals[..width], false, Some(&draft))?;
            drop(taps);
            m.cache().restore(&anchor)?;
            assert_eq!(digest(m)?, initial);
        }
    }
    Ok(())
}

fn load_target() -> Result<PrefixSession> {
    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing Flash-1017")?;
    let (session, _) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        GpuContext::new()?,
        2048,
        1024,
        Execution::Served,
        Some(bundle.manifest().text.identity_sha256.as_str()),
        Default::default(),
        None,
    )?;
    Ok(session)
}

#[test]
#[ignore = "requires trained bundle and reserved Metal host"]
fn served_serial_scratch_preserves_logits_and_cache() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut session = load_target()?;
    let mut prompt = vec![0, 128799];
    prompt.extend(
        [3476, 477, 277, 5801, 734, 26084]
            .into_iter()
            .cycle()
            .take(509),
    );
    session.prefill(&prompt, &EncodeOptions::new(ThinkingMode::Chat), None)?;
    let start = session.model.cache().snapshot()?;
    let tokens = [989, 20811, 28, 73615, 20255, 14];
    let mut fresh = Vec::new();
    for token in tokens {
        let logits = session.model.forward(&[token])?;
        let row = logits.as_logical_slice::<f32>()?;
        assert!(row.iter().all(|v| v.is_finite()));
        let expected = Sha256::digest(bytemuck::cast_slice::<f32, u8>(row));
        fresh.push((expected, digest(&mut session.model)?));
    }
    session.model.cache().restore(&start)?;
    let mut scratch = PromptScratch::default();
    let mut held = Vec::new();
    for (token, (expected, cache)) in tokens.into_iter().zip(fresh) {
        let mut logits = session.commit_token(token, &mut scratch)?;
        let row = logits.as_logical_mut_slice::<f32>()?;
        assert_eq!(Sha256::digest(bytemuck::cast_slice(row)), expected);
        assert_eq!(digest(&mut session.model)?, cache);
        // A consumer may mask a logit row in place and keep it alive across
        // the next append. Neither the next layer nor its output may alias it.
        row.fill(f32::NEG_INFINITY);
        held.push(logits);
    }
    for logits in held {
        assert!(logits
            .as_logical_slice::<f32>()?
            .iter()
            .all(|&v| v == f32::NEG_INFINITY));
    }
    Ok(())
}

#[test]
#[ignore = "requires trained bundle and reserved Metal host"]
fn served_joint_decode_matches_solo_logits_and_cache() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut session = load_target()?;
    session.reserve_slots(4)?;
    let m = &mut session.model;
    // Stagger compression, ring wraps and slot order. Each step starts from
    // the preceding joint result, including slots that sat out a round.
    for (slot, len) in [127, 128, 253, 511].into_iter().enumerate() {
        let mut prompt = vec![0, 128799];
        prompt.extend(
            [3476, 477, 277, 5801, 734, 26084]
                .into_iter()
                .cycle()
                .take(len - 2),
        );
        m.serve_batch(&[(slot, &prompt, &[], Some(0))])?;
    }
    let tokens = [[989], [20811], [28], [73615]];
    for slots in [&[3, 0][..], &[1, 3, 2], &[2, 0, 3, 1], &[0, 3, 1, 2]] {
        let mut solo = Vec::new();
        let mut requests = Vec::new();
        for &slot in slots {
            let before = m.cache_at(slot)?.snapshot()?;
            let request = (slot, &tokens[slot][..]);
            let logits = m.forward_batch(&[request])?.remove(0);
            solo.push((logits, image(m.cache_at(slot)?)?));
            m.cache_at(slot)?.restore(&before)?;
            requests.push(request);
        }
        let joint = m.forward_batch(&requests)?;
        assert_eq!(joint.len(), slots.len());
        for ((&slot, actual), (expected, cache)) in slots.iter().zip(joint).zip(solo) {
            assert_eq!(actual.shape(), expected.shape());
            let a = actual.as_logical_slice::<f32>()?;
            let b = expected.as_logical_slice::<f32>()?;
            assert_eq!(a.len(), b.len());
            for (col, (&x, &y)) in a.iter().zip(b).enumerate() {
                ensure!(
                    x.is_finite() && x.to_bits() == y.to_bits(),
                    "slots {slots:?} slot {slot} column {col}: {x} != {y}"
                );
            }
            ensure!(
                image(m.cache_at(slot)?)? == cache,
                "slots {slots:?} slot {slot} cache"
            );
        }
    }
    Ok(())
}
